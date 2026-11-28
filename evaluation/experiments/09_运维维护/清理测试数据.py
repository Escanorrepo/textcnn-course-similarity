# -*- coding: utf-8 -*-
"""
脚本：清理测试遗留数据
位置：evaluation/experiments/09_运维维护/清理测试数据.py

背景：
    自动化测试（01_安全权限 / 02_输入边界 / 03_注入 / 04_阈值 / 05_功能 / 06_持久化）
    每跑一轮就会创建一批临时账号（tst_a_xxx / tin_xxx / inj_xxx / thr_xxx / thv_xxx /
    per_xxx / fn_s1_xxx / dbg_xxx），并附带文件夹、文档与比对记录。
    多轮累积后账号 96 个、文档 140 份、记录 229 条，界面杂乱且干扰演示。

用法（默认只统计不删除）：
    ./.venv/Scripts/python.exe "evaluation/experiments/09_运维维护/清理测试数据.py"            # 预演（dry-run）
    ./.venv/Scripts/python.exe "evaluation/experiments/09_运维维护/清理测试数据.py" --apply    # 真正删除

安全边界：
    1. 只删用户名匹配测试前缀的**非 staff** 账号（admin / 教师账号永不触碰）；
    2. 只删这些账号名下的文档、文件夹、比对记录、操作/登录日志；
    3. 删除文档时同步删物理文件；文件缺失只告警不中断；
    4. 任何一步失败都记录堆栈并继续，最后汇总成功/失败数量。
"""

import os
import re
import sys
import django

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE_DIR)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
django.setup()

from django.contrib.auth.models import User
from check_system.models import Document, DetectRecord, Folder, OperationLog, LoginLog

# 测试账号命名前缀（大小写不敏感）：测试脚本每次运行按 "前缀_时间戳" 建号
TEST_USER_RE = re.compile(
    r"^(tst|tin|inj|thr|thv|per|fn|dbg|tmp|tst_|test)[_\-a-z0-9]*$", re.I)
# 保护名单：真实账号即便命中前缀也不动
PROTECTED = {"admin", "gjl", "uers"}


def find_test_users():
    """返回 (待删测试账号列表, 被保护名单拦下的候选列表)"""
    hits, protected = [], []
    for u in User.objects.all().order_by("id"):
        name = (u.username or "").strip()
        if not TEST_USER_RE.match(name):
            continue
        if u.is_staff or name.lower() in PROTECTED:
            protected.append(u)
            continue
        hits.append(u)
    return hits, protected


def main(apply=False):
    users, protected = find_test_users()
    docs = Document.objects.filter(user__in=users) if users else Document.objects.none()
    folders = Folder.objects.filter(user__in=users) if users else Folder.objects.none()
    records = DetectRecord.objects.filter(user__in=users) if users else DetectRecord.objects.none()
    op_logs = OperationLog.objects.filter(user__in=users) if users else OperationLog.objects.none()
    login_logs = LoginLog.objects.filter(user__in=users) if users else LoginLog.objects.none()

    print("=" * 62)
    print(f"模式：{'执行删除 (--apply)' if apply else '预演（不删除，仅统计）'}")
    print(f"测试账号 {len(users)} 个 | 保护账号 {len(protected)} 个")
    if users:
        print("  账号示例：" + ", ".join(u.username for u in users[:8]) + (" ..." if len(users) > 8 else ""))
    if protected:
        print("  受保护（不删除）：" + ", ".join(u.username for u in protected))
    print(f"待清理：文档 {docs.count()} 份 | 文件夹 {folders.count()} 个 | "
          f"比对记录 {records.count()} 条 | 操作日志 {op_logs.count()} 条 | 登录日志 {login_logs.count()} 条")
    print("=" * 62)

    if not apply:
        print("以上为预演结果。确认无误后加 --apply 执行删除。")
        return 0

    ok, failed = 0, 0
    removed_files = 0

    # 1) 文档：先删物理文件，再删数据库记录（文件缺失不阻断）
    for d in docs:
        try:
            path = d.filepath
            if path and os.path.exists(path):
                os.remove(path)
                removed_files += 1
            d.delete()
            ok += 1
        except Exception as e:                      # noqa: BLE001 逐条容错，最后汇总
            failed += 1
            print(f"  [失败] 删除文档 id={d.id} {d.filename}: {e}")

    # 2) 比对记录 / 文件夹 / 日志 / 账号
    for qs, label in ((records, "比对记录"), (folders, "文件夹"),
                      (op_logs, "操作日志"), (login_logs, "登录日志")):
        try:
            n = qs.delete()
            print(f"  已清理{label}：主记录 {n[0]} 条，关联对象 {sum(n[1].values())} 个")
        except Exception as e:
            failed += 1
            print(f"  [失败] 清理{label}: {e}")

    for u in users:
        try:
            u.delete()
            ok += 1
        except Exception as e:
            failed += 1
            print(f"  [失败] 删除账号 {u.username}: {e}")

    print("-" * 62)
    print(f"完成：文档删除 {ok} 项，物理文件 {removed_files} 个，账号 {len(users)} 个，失败 {failed} 项")
    print("剩余数据：")
    print(f"  用户 {User.objects.count()} | 文档 {Document.objects.count()} | "
          f"文件夹 {Folder.objects.count()} | 比对记录 {DetectRecord.objects.count()}")
    return 0


if __name__ == "__main__":
    main(apply="--apply" in sys.argv)
