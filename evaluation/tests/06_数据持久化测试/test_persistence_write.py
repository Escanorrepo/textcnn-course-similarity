# -*- coding: utf-8 -*-
"""
测试套件 06：数据持久化测试 — 阶段1（写入）
=============================================
目标：写入测试数据（文件夹/文档/比对记录/阈值），供重启后验证
方式：纯黑盒 HTTP
输出：persistence_write.json（写入清单，供验证脚本对比）
"""
import os
import sys
import datetime
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "_common"))
from http_client import Client, safe_json  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(os.path.dirname(BASE_DIR), "_report")
os.makedirs(REPORT_DIR, exist_ok=True)

TS = datetime.datetime.now().strftime("%m%d%H%M")
PASS = "123456aA"
U_NAME = f"per_{TS}"

print("=" * 60)
print("测试6 数据持久化 — 阶段1：写入测试数据")
print("=" * 60)

c = Client()
r = c.register(U_NAME, PASS, "您的学号", "20260007")
print(f"[注册] {U_NAME}: {'成功' if '注册成功' in r.text else r.text[:100]}")
r = c.login(U_NAME, PASS)
print(f"[登录] HTTP {r.status_code}")

snap = {"username": U_NAME, "time": datetime.datetime.now().isoformat()}

# 1. 创建文件夹
r = c.post("/api/create_folder/", data={"name": "持久化测试文件夹", "is_public": "false"})
j = safe_json(r)
folder_id = (j or {}).get("data", {}).get("id")
snap["folder_id"] = folder_id
print(f"[文件夹] id={folder_id} {j.get('msg') if j else ''}")

# 2. 上传两份文档（文件名带时间戳，避免同名版本机制干扰）
def get_doc_id(client, folder_id, filename):
    r = client.get("/api/docs/", params={"folder_id": folder_id})
    j = safe_json(r)
    if not j or j.get("code") != 200:
        return None
    for d in (j.get("data") or []):
        if d.get("name") == filename:
            return d.get("id")
    return None

F1 = f"持久化文档1_{TS}.txt"
F2 = f"持久化文档2_{TS}.txt"
txt1 = "数据库管理系统是用于创建、管理和处理数据库的软件系统，支持数据的定义、查询、更新与删除操作。".encode("utf-8")
txt2 = "数据结构中栈是一种后进先出的线性结构，队列是先进先出的线性结构，两者广泛应用于算法设计。".encode("utf-8")
r = c.upload(F1, txt1, folder_id=str(folder_id))
print(f"[上传1] {r.status_code} {r.text[:120]}")
r = c.upload(F2, txt2, folder_id=str(folder_id))
print(f"[上传2] {r.status_code} {r.text[:120]}")
doc1 = get_doc_id(c, folder_id, F1)
doc2 = get_doc_id(c, folder_id, F2)
snap["doc_ids"] = [doc1, doc2]
print(f"[文档] doc1={doc1} doc2={doc2}")

# 3. 两两比对，产生一条比对记录
r = c.post("/api/detect/", json_body={"id1": doc1, "id2": doc2, "exclude_question_bank": False})
j = safe_json(r)
snap["detect_result"] = {"sim": j.get("similarity"), "level": j.get("level")} if j else None
print(f"[比对] sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}")

# 4. 设置阈值 75/45/25（本账号自己的阈值文件）
r = c.post("/api/set_threshold/", data={"high": 75, "mid": 45, "basic": 25})
j = safe_json(r)
snap["threshold"] = {"high": 75, "mid": 45, "basic": 25}
print(f"[阈值] 设置75/45/25: {j.get('msg') if j else r.status_code}")

# 5. 读取比对记录列表确认
r = c.get("/api/records/")
j = safe_json(r)
records = (j or {}).get("data", [])
snap["record_count"] = len(records) if isinstance(records, list) else None
print(f"[记录] 当前记录条数={snap['record_count']}")

# 保存写入清单
with open(os.path.join(REPORT_DIR, "persistence_write.json"), "w", encoding="utf-8") as f:
    json.dump(snap, f, ensure_ascii=False, indent=2)
print("-" * 60)
print("阶段1写入完成，清单已保存：persistence_write.json")
print("请重启服务后运行 test_persistence_verify.py 验证")
