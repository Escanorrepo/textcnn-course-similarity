# -*- coding: utf-8 -*-
"""
测试套件 06：数据持久化测试 — 阶段2（验证）
=============================================
目标：服务重启后验证写入的数据仍然存在（文件夹/文档/记录/阈值/模型）
方式：纯黑盒 HTTP，读取 persistence_write.json 对比
输出：results_06.json + report_06_persistence.html
"""
import os
import sys
import json
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "_common"))
from http_client import Client, TestCase, ResultSet, safe_json  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(os.path.dirname(BASE_DIR), "_report")
LIB = "../_report/lib/echarts.min.js"
SNAP_PATH = os.path.join(REPORT_DIR, "persistence_write.json")

results = ResultSet("测试6 数据持久化测试（重启后验证）", "06_persistence")

# 读取写入清单
if not os.path.exists(SNAP_PATH):
    print("缺少 persistence_write.json，请先运行 test_persistence_write.py")
    sys.exit(1)
with open(SNAP_PATH, "r", encoding="utf-8") as f:
    snap = json.load(f)

USER = snap["username"]
FOLDER_ID = snap.get("folder_id")
DOC_IDS = snap.get("doc_ids", [])
EXPECT_TH = snap.get("threshold", {})
PASS = "123456aA"

print("=" * 60)
print("测试6 数据持久化 — 阶段2：重启后验证")
print(f"验证账号：{USER}")
print("=" * 60)

c = Client()
r = c.login(USER, PASS)
add = TestCase("持久化", "重启后账号可登录", "POST /login/", "POST /login/", "成功")
add.finish(r.status_code, r.text, f"状态码={r.status_code}（302为成功）",
           pass_rule=(r.status_code == 302))
results.add(add)

# 1. 文件夹仍在
r = c.get("/api/folders/")
j = safe_json(r)
folders = (j or {}).get("data", [])
folder_exists = any(str(f.get("id")) == str(FOLDER_ID) for f in folders)
add = TestCase("持久化", "重启后文件夹仍在", "GET /api/folders/", "GET /api/folders/", "成功")
add.finish(r.status_code, r.text,
           f"目标folder_id={FOLDER_ID}，存在={folder_exists}",
           pass_rule=(folder_exists and r.status_code == 200))
results.add(add)

# 2. 文档仍在（含文件夹内文档）
r = c.get("/api/docs/", params={"folder_id": FOLDER_ID})
j = safe_json(r)
doc_list = (j or {}).get("data", [])
found = [d for d in doc_list if str(d.get("id")) in [str(x) for x in DOC_IDS]]
add = TestCase("持久化", "重启后文档仍在", "GET /api/docs/?folder_id=...", "GET /api/docs/?folder_id=...", "成功")
add.finish(r.status_code, r.text,
           f"期望{doc_list and len(DOC_IDS) or 0}个文档，找到{len(found)}个：{found}",
           pass_rule=(len(found) == len(DOC_IDS) and r.status_code == 200))
results.add(add)

# 3. 比对记录仍在
r = c.get("/api/records/")
j = safe_json(r)
records = (j or {}).get("data", [])
rec_count = len(records) if isinstance(records, list) else 0
add = TestCase("持久化", "重启后比对记录仍在", "GET /api/records/", "GET /api/records/", "成功")
add.finish(r.status_code, r.text,
           f"重启后记录条数={rec_count}（重启前={snap.get('record_count')}）",
           pass_rule=(rec_count >= (snap.get("record_count") or 0) and r.status_code == 200))
results.add(add)

# 4. 阈值设置仍在
r = c.get("/api/threshold/")
j = safe_json(r)
th_ok = j and j.get("high") == EXPECT_TH.get("high") and \
    j.get("mid") == EXPECT_TH.get("mid") and j.get("basic") == EXPECT_TH.get("basic")
add = TestCase("持久化", "重启后阈值配置仍在", "GET /api/threshold/", "GET /api/threshold/", "成功")
add.finish(r.status_code, r.text,
           f"期望{EXPECT_TH}，实际high={j.get('high') if j else '-'} mid={j.get('mid') if j else '-'} basic={j.get('basic') if j else '-'}",
           pass_rule=(th_ok and r.status_code == 200))
results.add(add)

# 5. 模型加载状态
r = c.get("/api/model_info/")
j = safe_json(r)
model_ok = j and j.get("model_loaded") is True
add = TestCase("持久化", "重启后模型正常加载", "GET /api/model_info/", "GET /api/model_info/", "成功")
add.finish(r.status_code, r.text,
           f"model_loaded={j.get('model_loaded') if j else '-'} model={j.get('model_name') if j else '-'}",
           pass_rule=(model_ok and r.status_code == 200))
results.add(add)

# 6. 重启后仍可正常比对（功能完整）
if len(DOC_IDS) >= 2:
    r = c.post("/api/detect/", json_body={"id1": DOC_IDS[0], "id2": DOC_IDS[1],
                                         "exclude_question_bank": False})
    j = safe_json(r)
    add = TestCase("持久化", "重启后比对功能正常", "POST /api/detect/", "POST /api/detect/", "成功")
    add.finish(r.status_code, r.text,
               f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}",
               pass_rule=(r.status_code == 200 and j and j.get("code") == 200))
    results.add(add)

# 输出
s = results.summary()
print("-" * 60)
print(f"测试6完成：共{s['total']}个用例，通过{s['passed']}，未通过{s['failed']}，通过率{s['pass_rate']}%")
results.save_json(os.path.join(REPORT_DIR, "results_06.json"))
results.save_html(os.path.join(REPORT_DIR, "report_06_persistence.html"), lib_dir=LIB)
print(f"报告：{REPORT_DIR}/report_06_persistence.html")
