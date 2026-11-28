# -*- coding: utf-8 -*-
"""
只读探查脚本：仅查询数据库，不写入、不修改任何数据
用途：了解系统现有账号，供黑盒测试规划使用
"""
import sqlite3

DB = r"D:\TxtCNN\db.sqlite3"

conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
cur = conn.cursor()

print("=== auth_user 用户列表 ===")
for r in cur.execute("SELECT id, username, is_staff, is_superuser, is_active, email FROM auth_user"):
    print(dict(r))

print("\n=== 关键数据表行数 ===")
for t in ["auth_user", "check_system_document", "check_system_folder",
          "check_system_detectrecord", "check_system_userprofile",
          "check_system_operationlog", "check_system_questionbank"]:
    try:
        n = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"{t}: {n}")
    except Exception as e:
        print(f"{t}: ERROR {e}")

print("\n=== folder 表结构样例（is_public 字段） ===")
try:
    for r in cur.execute("SELECT id, name, user_id, is_public FROM check_system_folder LIMIT 10"):
        print(dict(r))
except Exception as e:
    print("ERROR", e)

print("\n=== config 目录阈值文件 ===")
import os
cfg = r"D:\TxtCNN\config"
if os.path.isdir(cfg):
    for f in sorted(os.listdir(cfg)):
        print(f)
conn.close()
