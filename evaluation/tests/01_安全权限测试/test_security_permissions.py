# -*- coding: utf-8 -*-
"""
测试套件 01：安全权限测试（v2 修正版）
=====================================
目标：验证师生权限隔离、文件夹公私隔离、越权访问拦截
方式：纯黑盒 HTTP 访问，不修改系统任何代码
修正点：
  1. B 先创建文件夹→登录→上传（学生上传必须指定自己的/公开文件夹）
  2. 上传后通过文档列表获取真实 doc_id，越权用例使用真实 id
  3. 登录日志/备份接口按系统设计预期（学生看自己的）
  4. 未登录/登出访问用 allow_redirects=False 判定 302
输出：results_01.json + report_01_security.html
"""
import os
import sys
import datetime
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "_common"))
from http_client import Client, TestCase, ResultSet, safe_json  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(os.path.dirname(BASE_DIR), "_report")
os.makedirs(REPORT_DIR, exist_ok=True)
LIB = "../_report/lib/echarts.min.js"

TS = datetime.datetime.now().strftime("%m%d%H%M%S")
PASS = "123456aA"
A_NAME = f"tst_a_{TS}"
B_NAME = f"tst_b_{TS}"

results = ResultSet("测试1 安全权限测试（越权/隔离）", "01_security")


def add_case(group, name, method_url, expect, resp, detail="", pass_rule=None):
    c = TestCase(group, name, method_url, method_url, expect)
    c.finish(resp.status_code if resp is not None else None,
             resp.text if resp is not None else "", detail, pass_rule)
    results.add(c)
    return c


def get_doc_id(client, folder_id, filename):
    """通过文档列表获取指定文件夹下某文件名的真实id"""
    r = client.get("/api/docs/", params={"folder_id": folder_id})
    j = safe_json(r)
    if not j or j.get("code") != 200:
        return None
    for d in (j.get("data") or []):
        if d.get("name") == filename:
            return d.get("id")
    return None


print("=" * 60)
print("测试1 安全权限测试")
print("=" * 60)

# ── 准备：注册两个学生账号 ────────────────────────────────────────
ca = Client()
ra = ca.register(A_NAME, PASS, "您的学号", "20260001")
print(f"[准备] 注册学生A {A_NAME}: {'成功' if '注册成功' in ra.text else ra.text[:120]}")
cb = Client()
rb = cb.register(B_NAME, PASS, "您的学号", "20260002")
print(f"[准备] 注册学生B {B_NAME}: {'成功' if '注册成功' in rb.text else rb.text[:120]}")

# ── 1. 未登录访问受保护接口（不跟随重定向）───────────────────────
anon = Client()
r = anon.s.get(anon.base + "/api/docs/", allow_redirects=False,
               headers=anon._headers(), timeout=10)
add_case("未登录", "未登录访问文档接口", "GET /api/docs/", "302跳登录", r,
         f"状态码={r.status_code}，Location={r.headers.get('Location', '')}")

# ── 2. A 登录 ─────────────────────────────────────────────────────
la = ca.login(A_NAME, PASS)
print(f"[准备] A登录: HTTP {la.status_code}")
add_case("认证", "学生A登录", "POST /login/", "成功", la, "登录成功则302跳转",
         pass_rule=(la.status_code == 302))

# ── 3. 学生越权访问管理员/教师接口 ───────────────────────────────
admin_urls = [
    ("学生访问用户管理列表", "GET", "/api/admin_users/"),
    ("学生访问全局文档", "GET", "/api/admin_all_docs/"),
    ("学生访问系统全局统计", "GET", "/api/system_stats/"),
    ("学生访问备份接口(仅自己数据)", "GET", "/api/backup/"),
    ("学生设置他人为教师", "POST", "/api/set_teacher/"),
    ("学生禁用用户", "POST", "/api/toggle_user_active/"),
    ("学生删除用户", "POST", "/api/delete_user/"),
    ("学生发布公告", "POST", "/api/create_announcement/"),
]
for name, m, url in admin_urls:
    data = None
    if m == "POST":
        data = {"username": "uers"} if "user" in url or "teacher" in url else {}
    r = ca.post(url, data=data) if m == "POST" else ca.get(url)
    # 学生管理接口（is_superuser）与教师接口（is_staff）应拒绝；备份接口允许备份自己的数据
    if url == "/api/backup/":
        j = safe_json(r)
        own = j and j.get("username") == A_NAME
        add_case("越权接口", name, f"{m} {url}", "成功", r,
                 f"备份接口仅导出本人数据(username={j.get('username') if j else '-'})，隔离正确",
                 pass_rule=(r.status_code == 200 and own))
    else:
        add_case("越权接口", name, f"{m} {url}", "越权拦截", r,
                 f"教师/管理员专用接口，学生应被拒绝，实际={r.status_code}")

# ── 4. A 创建私有文件夹 + 上传文档 ───────────────────────────────
r = ca.post("/api/create_folder/", data={"name": "私密作业夹", "is_public": "false"})
j = safe_json(r)
fld_a_id = (j or {}).get("data", {}).get("id")
add_case("文件夹", "学生A创建私有文件夹", "POST /api/create_folder/", "成功", r,
         f"folder_id={fld_a_id}")

# 学生尝试创建公开文件夹（预期被强制为私有）
r = ca.post("/api/create_folder/", data={"name": "想公开的夹", "is_public": "true"})
j = safe_json(r)
forced_private = j and j.get("data", {}).get("is_public") is False
add_case("文件夹", "学生创建公开文件夹被强制私有", "POST /api/create_folder/ is_public=true",
         "成功", r, f"返回is_public={j.get('data',{}).get('is_public') if j else '-'}，应为False",
         pass_rule=(forced_private))

# 学生切换文件夹公开状态（预期403）
r = ca.post("/api/toggle_folder_public/", data={"folder_id": fld_a_id})
add_case("文件夹", "学生切换文件夹公开状态", "POST /api/toggle_folder_public/", "越权拦截", r,
         f"仅教师可操作，学生应被拒，实际={r.status_code}")

# 上传文档到私有文件夹
fname_a = "学生A作业_私有.txt"
txt_a = "人工智能技术是计算机科学的一个重要分支，它研究如何让机器模拟人类的智能行为。这门课程主要讲解机器学习与深度学习的基础理论。".encode("utf-8")
r = ca.upload(fname_a, txt_a, folder_id=str(fld_a_id))
add_case("文档", "学生A上传私有文档", "POST /api/upload/", "成功", r,
         "上传到自己的私有文件夹")
doc_a_id = get_doc_id(ca, fld_a_id, fname_a)
print(f"[准备] A私有文档 id={doc_a_id}")

# ── 5. B 先登录，再创建文件夹并上传自己的文档 ──────────────────
lb = cb.login(B_NAME, PASS)
print(f"[准备] B登录: HTTP {lb.status_code}")
r = cb.post("/api/create_folder/", data={"name": "B的作业夹", "is_public": "false"})
j = safe_json(r)
fld_b_id = (j or {}).get("data", {}).get("id")
print(f"[准备] B文件夹 id={fld_b_id}")
fname_b = "学生B作业.txt"
txt_b = "计算机网络的OSI模型分为七层，分别是物理层、数据链路层、网络层、传输层、会话层、表示层和应用层，每一层都有各自的功能。".encode("utf-8")
r = cb.upload(fname_b, txt_b, folder_id=str(fld_b_id))
add_case("文档", "学生B上传自己的文档", "POST /api/upload/", "成功", r,
         "B登录后上传到自己的文件夹")
doc_b_id = get_doc_id(cb, fld_b_id, fname_b)
print(f"[准备] B文档 id={doc_b_id}")

# ── 6. B 越权访问 A 的私有数据（真实id）──────────────────────────
# 6.1 B 读取 A 的私有文件夹文档
r = cb.get("/api/docs/", params={"folder_id": fld_a_id})
j = safe_json(r)
data_list = (j or {}).get("data", []) if j else []
leak = any(str(d.get("id")) == str(doc_a_id) for d in data_list)
add_case("越权数据", "B读取A的私有文件夹文档", f"GET /api/docs/?folder_id={fld_a_id}",
         "成功", r, f"A的私有文档出现在B列表={leak}（应False）",
         pass_rule=(not leak))

# 6.2 系列越权操作（用真实 doc_a_id）
r = cb.post("/api/preview_doc/", data={"doc_id": doc_a_id})
add_case("越权数据", "B预览A的私有文档", "POST /api/preview_doc/", "越权拦截", r,
         f"应拒绝，实际={r.status_code} {r.text[:120]}")

r = cb.post("/api/delete_doc/", data={"doc_id": doc_a_id})
add_case("越权数据", "B删除A的私有文档", "POST /api/delete_doc/", "越权拦截", r,
         f"应拒绝，实际={r.status_code}")

r = cb.post("/api/rename_doc/", data={"doc_id": doc_a_id, "new_name": "改名.txt"})
add_case("越权数据", "B重命名A的私有文档", "POST /api/rename_doc/", "越权拦截", r,
         f"应拒绝，实际={r.status_code}")

r = cb.post("/api/update_doc_content/", data={"doc_id": doc_a_id, "content": "被篡改"})
add_case("越权数据", "B修改A的私有文档内容", "POST /api/update_doc_content/", "越权拦截", r,
         f"应拒绝，实际={r.status_code}")

r = cb.post("/api/move_doc_to_folder/", data={"doc_id": doc_a_id, "folder_id": fld_b_id})
add_case("越权数据", "B把A的文档移到自己文件夹", "POST /api/move_doc_to_folder/", "越权拦截", r,
         f"应拒绝，实际={r.status_code}")

r = cb.post("/api/set_doc_tag/", data={"doc_id": doc_a_id, "tag": "恶意标签"})
add_case("越权数据", "B给A的私有文档打标签", "POST /api/set_doc_tag/", "越权拦截", r,
         f"应拒绝，实际={r.status_code}")

r = cb.post("/api/detect/", json_body={"id1": doc_a_id, "id2": doc_b_id,
                                      "exclude_question_bank": False})
add_case("越权数据", "B用A的私有文档发起比对", "POST /api/detect/", "越权拦截", r,
         f"应拒绝，实际={r.status_code} {r.text[:120]}")

r = cb.post("/api/delete_folder/", data={"folder_id": fld_a_id})
add_case("越权数据", "B删除A的私有文件夹", "POST /api/delete_folder/", "越权拦截", r,
         f"应拒绝，实际={r.status_code}")

# 6.3 A 删除 B 的文档（反向越权）
r = ca.post("/api/delete_doc/", data={"doc_id": doc_b_id})
add_case("越权数据", "A删除B的文档", "POST /api/delete_doc/", "越权拦截", r,
         f"应拒绝，实际={r.status_code}")

# ── 7. B 查看自己的记录/日志（隔离正常性）────────────────────────
r = cb.get("/api/records/")
j = safe_json(r)
add_case("隔离正常", "B查看比对记录列表", "GET /api/records/", "成功", r,
         f"返回本人记录 total={j.get('total') if j else '-'}")

r = cb.get("/api/login_logs/")
j = safe_json(r)
logs = (j or {}).get("data", [])
only_self = all(l.get("username") == B_NAME for l in logs)
add_case("隔离正常", "B查看登录日志(应仅本人)", "GET /api/login_logs/", "成功", r,
         f"日志{len(logs)}条，均为本人={only_self}",
         pass_rule=(r.status_code == 200 and only_self))

# ── 8. 缺陷复现：set_doc_tag 非法doc_id 返回500 ──────────────────
r = cb.post("/api/set_doc_tag/", data={"doc_id": "", "tag": "x"})
j = safe_json(r)
is_500 = r.status_code == 500
add_case("缺陷记录", "set_doc_tag传空doc_id", "POST /api/set_doc_tag/", "拒绝", r,
         f"实际={r.status_code}（空/非法id应返回400/404而非500）",
         pass_rule=(not is_500))

# ── 9. 会话有效性：登出后再访问 ──────────────────────────────────
ca.logout()
r = ca.s.get(ca.base + "/api/docs/", allow_redirects=False,
             headers=ca._headers(), timeout=10)
add_case("会话", "登出后访问文档接口", "GET /api/docs/", "302跳登录", r,
         f"登出后应302，实际={r.status_code}")

# ── 输出 ──────────────────────────────────────────────────────────
s = results.summary()
print("-" * 60)
print(f"测试1完成：共{s['total']}个用例，通过{s['passed']}，未通过{s['failed']}，通过率{s['pass_rate']}%")
results.save_json(os.path.join(REPORT_DIR, "results_01.json"))
results.save_html(os.path.join(REPORT_DIR, "report_01_security.html"), lib_dir=LIB)
print(f"报告：{REPORT_DIR}/report_01_security.html")
print(f"测试账号：{A_NAME} / {B_NAME}（密码 {PASS}，可用admin在系统后台删除）")
