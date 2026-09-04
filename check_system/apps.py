# -*- coding: utf-8 -*-
"""
模块：apps.py
功能：check_system应用的Django配置类
主要作用：
   - 注册应用名称
   - 在Django启动时自动加载TextCNN模型（ready方法）
"""
from django.apps import AppConfig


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
        """
        from check_system.views import load_model
        print("\n======== 正在加载 TextCNN 模型 ========")
        net = load_model()
        if net is not None:
            print("✅ 模型文件存在，加载完成！查重功能可用")
        else:
            print("❌ 未检测到训练好的模型，请进入训练页面完成训练")
        print("====================================\n")
