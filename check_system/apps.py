# -*- coding: utf-8 -*-
"""
模块：apps.py
功能：check_system应用的Django配置类
主要作用：
   - 注册应用名称
   - 在Django启动时自动加载TextCNN模型（ready方法）
"""
from django.apps import AppConfig


def _enable_sqlite_wal(sender, connection, **kwargs):
    """SQLite 连接建立后启用 WAL 日志模式。

    目的：默认 rollback journal 在"一个写事务进行时"会阻塞其他读，本系统会同时
    有查重写入记录与列表读取，容易出现 database is locked；WAL 允许读写并行，
    并配合 busy_timeout 让短暂竞争自动重试而非直接失败。
    说明：journal_mode 是数据库文件的持久属性，重复执行幂等；synchronous=NORMAL
    在 WAL 下仍保证崩溃一致性，仅降低 fsync 次数。
    """
    if connection.vendor != "sqlite":
        return
    try:
        with connection.cursor() as cursor:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA busy_timeout=20000;")
    except Exception as e:                      # 只读介质等极端环境下降级，不阻塞启动
        print(f"⚠️ SQLite WAL 启用失败（不影响功能）: {e}")


class CheckSystemConfig(AppConfig):
    """
    check_system应用的配置类。
    在Django项目启动时自动执行ready()方法，预加载TextCNN模型到内存，
    避免首次查重请求时才加载模型导致响应延迟。
    """
    default_auto_field = 'django.db.models.BigAutoField'  # 主键自增字段类型
    name = "check_system"                                 # 应用名称

    def ready(self):
        """
        Django应用启动完成后的钩子函数。
        延迟导入load_model避免循环依赖，加载训练好的TextCNN模型。
        加载成功/失败均在控制台打印提示信息。

        启动期预热：
            模型前向（CUDA 上下文与 kernel 编译，约 170ms）与 jieba 词典加载（约 380ms）
            均为一次性开销。若不在启动时预热，服务的第一个查重请求会独自承担，
            表现为"第一次查重明显慢、之后很快"。
        """
        from check_system.views import load_model
        print("\n======== 正在加载 TextCNN 模型 ========")
        net = load_model()
        if net is not None:
            print("✅ 模型文件存在，加载完成！查重功能可用")
        else:
            print("❌ 未检测到训练好的模型，请进入训练页面完成训练")
        print("====================================\n")

        # 注册账号删除的文件联动清理（pre_delete User，覆盖页面/脚本/admin 所有删除路径）
        from check_system.user_files import register_user_cleanup_signal
        register_user_cleanup_signal()

        # 数据库连接级优化：启用 WAL（读写可并行），避免并发查重时锁等待
        from django.db.backends.signals import connection_created
        connection_created.connect(_enable_sqlite_wal, dispatch_uid="check_system.sqlite_wal")

        # 预热 jieba 分词词典（首次调用需加载词典，约 380ms）
        try:
            from check_system.text_preprocess import seg_text
            seg_text("预热分词词典")
            print("✅ 分词词典已预热")
        except Exception as e:
            print(f"⚠️ 分词词典预热失败（不影响功能）: {e}")
