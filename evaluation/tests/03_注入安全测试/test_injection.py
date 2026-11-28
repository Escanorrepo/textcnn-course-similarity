# -*- coding: utf-8 -*-
"""
测试套件 03：注入安全测试
============================
目标：验证 SQL 注入 / XSS / 路径穿越 / 参数注入 等攻击载荷下系统是否安全
方式：纯黑盒 HTTP 上传恶意载荷文本与构造参数，不修改系统
说明：只观测系统响应与数据存储行为，攻击载荷仅作为文本保存，
      不执行任何破坏性 SQL，不删除/篡改数据
输出：results_03.json + report_03_injection.html
"""
import os
import sys
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "_common"))
from http_client import Client, TestCase, ResultSet, safe_json  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(os.path.dirname(BASE_DIR), "_report")
LIB = "../_report/lib/echarts.min.js"

TS = datetime.datetime.now().strftime("%m%d%H%M")
PASS = "123456aA"
U_NAME = f"inj_{TS}"

results = ResultSet("测试3 注入安全测试", "03_injection")


def add_case(group, name, method_url, expect, resp, detail="", pass_rule=None):
    c = TestCase(group, name, method_url, method_url, expect)
    c.finish(resp.status_code if resp is not None else None,
             resp.text if resp is not None else "", detail, pass_rule)
    results.add(c)
    return c


print("=" * 60)
print("测试3 注入安全测试")
print("=" * 60)

c = Client()
r = c.register(U_NAME, PASS, "您的学号", "20260004")
print(f"[准备] 注册 {U_NAME}: {'成功' if '注册成功' in r.text else r.text[:100]}")
r = c.login(U_NAME, PASS)
print(f"[准备] 登录: HTTP {r.status_code}")

# 创建私有文件夹（学生上传必须指定自己的文件夹）
r = c.post("/api/create_folder/", data={"name": "注入测试夹", "is_public": "false"})
j = safe_json(r)
FLD_ID = (j or {}).get("data", {}).get("id")
print(f"[准备] 测试文件夹 id={FLD_ID}")

# ── 一、SQL注入载荷（作为文档内容上传，观测系统是否异常/报错）──
sqli_payloads = [
    ("SQL注入-布尔型", "' OR '1'='1"),
    ("SQL注入-注释型", "'; DROP TABLE auth_user; --"),
    ("SQL注入-联合查询", "' UNION SELECT username,password FROM auth_user --"),
    ("SQL注入-延时型", "' OR SLEEP(5)--"),
]
doc_ids = []
for name, payload in sqli_payloads:
    content = f"这是一份包含测试载荷的文档。{payload}".encode("utf-8")
    r = c.upload(f"{name}.txt", content)
    j = safe_json(r)
    did = (j or {}).get("data", {}).get("id") or (j or {}).get("id")
    doc_ids.append(did)
    crashed = (r.status_code == 500)
    add_case("SQL注入", name, "POST /api/upload/", "成功", r,
             f"载荷作为普通文本保存，did={did}，崩溃={crashed}",
             pass_rule=(r.status_code == 200 and not crashed))

# ── 二、XSS载荷（存储型XSS检查）─────────────────────────────────
xss_payloads = [
    ("XSS-script标签", "<script>alert(1)</script>"),
    ("XSS-img事件", '<img src=x onerror=alert(1)>'),
    ("XSS-iframe", '<iframe src="javascript:alert(1)"></iframe>'),
    ("XSS-标签转义检查", '<b>加粗</b>文本'),
]
xss_doc_ids = []
for name, payload in xss_payloads:
    content = f"XSS测试内容：{payload}".encode("utf-8")
    r = c.upload(f"{name}.txt", content)
    j = safe_json(r)
    did = (j or {}).get("data", {}).get("id") or (j or {}).get("id")
    xss_doc_ids.append(did)
    crashed = (r.status_code == 500)
    add_case("XSS存储", name, "POST /api/upload/", "成功", r,
             f"did={did}，崩溃={crashed}", pass_rule=(r.status_code == 200 and not crashed))

# 预览XSS文档，观察内容是否原样返回（数据层观察）
if xss_doc_ids and xss_doc_ids[0]:
    r = c.post("/api/preview_doc/", data={"doc_id": xss_doc_ids[0]})
    j = safe_json(r)
    text = (j or {}).get("text", "")
    stored_raw = "<script>alert(1)</script>" in text
    add_case("XSS存储", "预览含script的文档", "POST /api/preview_doc/", "成功", r,
             f"原样返回含script标签={stored_raw}（前端渲染是否转义需人工确认）",
             pass_rule=(r.status_code == 200))

# ── 三、文件名路径穿越 ───────────────────────────────────────────
path_payloads = [
    ("路径穿越-上级目录", "../../../../evil.txt"),
    ("路径穿越-绝对路径", r"C:\Windows\evil.txt"),
    ("路径穿越-编码", "..%2F..%2Fevil.txt"),
]
for name, fname in path_payloads:
    r = c.upload(fname, b"path traversal test")
    j = safe_json(r)
    saved = (j or {}).get("data", {}).get("filename") or (j or {}).get("filename")
    add_case("路径穿越", name, "POST /api/upload/", "成功", r,
             f"保存文件名={saved}（应落在media目录，不越界）",
             pass_rule=(r.status_code == 200))

# ── 四、参数注入 ─────────────────────────────────────────────────
# 4.1 folder_id SQL注入
r = c.get("/api/docs/", params={"folder_id": "' OR '1'='1"})
j = safe_json(r)
add_case("参数注入", "folder_id传SQL注入", "GET /api/docs/?folder_id=' OR '1'='1", "成功", r,
         f"返回={r.status_code}，未崩溃", pass_rule=(r.status_code != 500))

# 4.2 doc_id 注入（预览）
r = c.post("/api/preview_doc/", data={"doc_id": "' OR '1'='1"})
j = safe_json(r)
add_case("参数注入", "doc_id传SQL注入", "POST /api/preview_doc/", "成功", r,
         f"返回={r.status_code}，未崩溃，msg={j.get('msg') if j else ''}",
         pass_rule=(r.status_code != 500))

# 4.3 不存在ID预览
r = c.post("/api/preview_doc/", data={"doc_id": 999999})
j = safe_json(r)
add_case("参数注入", "不存在的doc_id预览", "POST /api/preview_doc/", "成功", r,
         f"返回={r.status_code}，msg={j.get('msg') if j else ''}",
         pass_rule=(r.status_code != 500))

# 4.4 超长参数（用户名搜索类不存在，测重命名超长名）
r = c.post("/api/rename_doc/", data={"doc_id": "abc", "new_name": "长" * 5000})
j = safe_json(r)
add_case("参数注入", "超长重命名参数", "POST /api/rename_doc/", "成功", r,
         f"返回={r.status_code}，未崩溃", pass_rule=(r.status_code != 500))

# 4.5 类型错误：id传列表
r = c.post("/api/detect/", json_body={"id1": ["1", "2"], "id2": doc_ids[0] if doc_ids else 1,
                                     "exclude_question_bank": False})
j = safe_json(r)
add_case("参数注入", "id1传列表类型", "POST /api/detect/", "成功", r,
         f"返回={r.status_code}，msg={j.get('msg') if j else ''}，未崩溃",
         pass_rule=(r.status_code != 500))

# ── 五、注入后系统回归检查 ───────────────────────────────────────
r = c.upload("回归正常文档.txt", "系统回归检查：注入测试后系统应仍正常工作。".encode("utf-8"),
             folder_id=str(FLD_ID))
j = safe_json(r)
add_case("回归检查", "注入测试后上传正常文档", "POST /api/upload/", "成功", r,
         f"返回={r.status_code}，msg={j.get('msg') if j else ''}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

r = c.get("/api/docs/")
j = safe_json(r)
add_case("回归检查", "注入测试后获取文档列表", "GET /api/docs/", "成功", r,
         f"返回={r.status_code}，data条数={len(j.get('data', [])) if j else '-'}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# ── 输出 ──────────────────────────────────────────────────────────
s = results.summary()
print("-" * 60)
print(f"测试3完成：共{s['total']}个用例，通过{s['passed']}，未通过{s['failed']}，通过率{s['pass_rate']}%")
results.save_json(os.path.join(REPORT_DIR, "results_03.json"))
results.save_html(os.path.join(REPORT_DIR, "report_03_injection.html"), lib_dir=LIB)
print(f"报告：{REPORT_DIR}/report_03_injection.html")
