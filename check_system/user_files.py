# -*- coding: utf-8 -*-
r"""
模块：user_files.py
功能：账号删除时联动清理其磁盘附属文件（根治孤儿文件问题）

背景：用户关联数据在数据库中靠 Django ORM 的 CASCADE 级联删除，但阈值 JSON、
题库 JSON、题库目录、文档原件都是磁盘文件，与数据库无外键关系，CASCADE 管不到。
通过 pre_delete(User) 信号统一拦截所有删除路径（页面 API、运维脚本、Django admin），
在数据库记录被删之前清理文件。

清理范围（严格按用户 ID 拼精确路径，绝不使用通配符）：
  config/threshold/threshold_<id>.json 与 .bak、
  config/question_bank/question_bank_<id>.json、
  media/question_bank/user_<id>/ 题库目录、该用户文档的 filepath 物理文件。
删除前先整体备份到 D:\workbuddybak\账号清理\<用户名>\，失败只告警不中断删除。
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       账号删除时联动清理磁盘附属文件（备份→精确删除）
#  二       pre_delete 信号注册（覆盖页面/脚本/admin 所有删除路径）
# ═════════════════════════════════════════════════════════════
import os
import shutil
import logging

logger = logging.getLogger(__name__)



# ── 清理函数 ────────────────────────────────────────────────────────
#    用途：删除账号前把其文档原件、阈值 JSON、题库 JSON、题库目录整体备份到 workbuddybak 后按精确文件名删除
#    包含：cleanup_user_files(user_id, username)
def cleanup_user_files(user_id, username):
    """删除账号前备份并清理其磁盘附属文件，返回已清理项数量。"""
    # 备份根目录：Windows 保持 D:\ 原行为；Linux 走项目同级 backup，可用环境变量覆盖
    backup_root = os.environ.get("TXTCNN_BACKUP_DIR")
    if not backup_root:
        backup_root = "D:\\" if os.name == "nt" else "/opt/TxtCNN/backup"
    backup_dir = os.path.join(backup_root, "workbuddybak", "账号清理",
                              username or f"uid_{user_id}")
    cleaned = []
    try:
        os.makedirs(backup_dir, exist_ok=True)
    except Exception as e:
        logger.warning("账号文件清理：备份目录创建失败 %s: %s", backup_dir, e)

    def _remove_file(path):
        if not path or not os.path.isfile(path):
            return
        try:
            if os.path.isdir(backup_dir):
                shutil.copy2(path, os.path.join(backup_dir, os.path.basename(path)))
            os.remove(path)
            cleaned.append(os.path.basename(path))
        except Exception as e:
            logger.warning("账号文件清理失败 %s: %s", path, e)

    from django.conf import settings
    # 文档原件：pre_delete 阶段关联 Document 记录还在，能取到 filepath
    from check_system.models import Document
    for doc in Document.objects.filter(user_id=user_id).exclude(filepath=""):
        _remove_file(doc.filepath)

    # 阈值与题库 JSON（精确文件名，与 common.py 的路径规则一致）
    _remove_file(os.path.join(settings.BASE_DIR, "config", "threshold", f"threshold_{user_id}.json"))
    _remove_file(os.path.join(settings.BASE_DIR, "config", "threshold", f"threshold_{user_id}.json.bak"))
    _remove_file(os.path.join(settings.BASE_DIR, "config", "question_bank", f"question_bank_{user_id}.json"))

    # 题库上传目录
    qb_dir = os.path.join(settings.BASE_DIR, "media", "question_bank", f"user_{user_id}")
    if os.path.isdir(qb_dir):
        try:
            if os.path.isdir(backup_dir):
                shutil.copytree(qb_dir, os.path.join(backup_dir, "题库文件"), dirs_exist_ok=True)
            shutil.rmtree(qb_dir)
            cleaned.append("题库目录")
        except Exception as e:
            logger.warning("题库目录清理失败 %s: %s", qb_dir, e)

    if cleaned:
        logger.info("账号 %s 文件清理完成：%d 项，备份于 %s", username, len(cleaned), backup_dir)
    return len(cleaned)



# ── 信号注册 ────────────────────────────────────────────────────────
#    用途：注册 pre_delete(User) 信号，使任何路径删除账号都自动触发文件清理
#    包含：register_user_cleanup_signal
def register_user_cleanup_signal():
    """注册 pre_delete(User) 信号：任何路径删除账号都会清理其磁盘文件。"""
    from django.db.models.signals import pre_delete
    from django.contrib.auth.models import User
    from django.dispatch import receiver

    @receiver(pre_delete, sender=User, dispatch_uid="check_system.user_file_cleanup")
    def _on_user_delete(sender, instance, **kwargs):
        try:
            cleanup_user_files(instance.id, instance.username)
        except Exception as e:
            # 清理失败不能阻断账号删除（DB 侧仍应正常完成）
            logger.exception("账号 %s 文件清理异常（不影响账号删除）: %s",
                             instance.username, e)
