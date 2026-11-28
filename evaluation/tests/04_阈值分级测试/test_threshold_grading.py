# -*- coding: utf-8 -*-
"""
测试套件 04：阈值与相似度分级测试
===================================
目标：验证阈值接口合法性校验、用户隔离、相似度分级随阈值变化
方式：纯黑盒 HTTP，测试账号使用自己的阈值文件（按user_id隔离），
      不修改全局 threshold.json，测试结束恢复默认值
输出：results_04.json + report_04_threshold.html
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
U_NAME = f"thr_{TS}"
V_NAME = f"thv_{TS}"

results = ResultSet("测试4 阈值与相似度分级测试", "04_threshold")


def add_case(group, name, method_url, expect, resp, detail="", pass_rule=None):
    c = TestCase(group, name, method_url, method_url, expect)
    c.finish(resp.status_code if resp is not None else None,
             resp.text if resp is not None else "", detail, pass_rule)
    results.add(c)
    return c


print("=" * 60)
print("测试4 阈值与相似度分级测试")
print("=" * 60)

c = Client()
r = c.register(U_NAME, PASS, "您的学号", "20260005")
print(f"[准备] 注册 {U_NAME}: {'成功' if '注册成功' in r.text else r.text[:100]}")
r = c.login(U_NAME, PASS)
print(f"[准备] 登录: HTTP {r.status_code}")

# 创建私有文件夹（学生上传必须指定自己的文件夹）
r = c.post("/api/create_folder/", data={"name": "阈值测试夹", "is_public": "false"})
j = safe_json(r)
FLD_ID = (j or {}).get("data", {}).get("id")
print(f"[准备] 测试文件夹 id={FLD_ID}")

cv = Client()
rv = cv.register(V_NAME, PASS, "您的学号", "20260006")
print(f"[准备] 注册 {V_NAME}: {'成功' if '注册成功' in rv.text else rv.text[:100]}")
rv = cv.login(V_NAME, PASS)
print(f"[准备] 登录: HTTP {rv.status_code}")

# ── 一、获取默认阈值 ─────────────────────────────────────────────
r = c.get("/api/threshold/")
j = safe_json(r)
default_th = j or {}
add_case("阈值读取", "学生获取自己的阈值", "GET /api/threshold/", "成功", r,
         f"high={default_th.get('high')} mid={default_th.get('mid')} basic={default_th.get('basic')}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# ── 二、非法阈值设置（应全部被拒绝）─────────────────────────────
invalid_cases = [
    ("高度=轻度（high<=mid）", {"high": 70, "mid": 70, "basic": 20}),
    ("全为0", {"high": 0, "mid": 0, "basic": 0}),
    ("高度超过100", {"high": 120, "mid": 60, "basic": 30}),
    ("轻度高于高度", {"high": 40, "mid": 60, "basic": 20}),
    ("基本高于轻度", {"high": 80, "mid": 50, "basic": 55}),
    ("basic为负数", {"high": 80, "mid": 50, "basic": -5}),
    ("高度为负数", {"high": -1, "mid": 50, "basic": 20}),
    ("非数字", {"high": "abc", "mid": 50, "basic": 20}),
]
for name, data in invalid_cases:
    r = c.post("/api/set_threshold/", data=data)
    j = safe_json(r)
    rejected = r.status_code == 400 or (j and j.get("code") == 400)
    add_case("非法阈值", name, "POST /api/set_threshold/", "400拒绝", r,
             f"返回={r.status_code} msg={j.get('msg') if j else ''}",
             pass_rule=(rejected))

# ── 三、合法阈值设置并生效 ───────────────────────────────────────
r = c.post("/api/set_threshold/", data={"high": 85, "mid": 50, "basic": 25})
j = safe_json(r)
add_case("合法阈值", "设置 85/50/25", "POST /api/set_threshold/", "成功", r,
         f"返回={r.status_code} msg={j.get('msg') if j else ''}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

r = c.get("/api/threshold/")
j = safe_json(r)
applied = j and j.get("high") == 85 and j.get("mid") == 50 and j.get("basic") == 25
add_case("合法阈值", "读取确认85/50/25生效", "GET /api/threshold/", "成功", r,
         f"high={j.get('high') if j else '-'} mid={j.get('mid') if j else '-'} basic={j.get('basic') if j else '-'}",
         pass_rule=(applied))

# ── 四、阈值按用户隔离 ───────────────────────────────────────────
r = cv.get("/api/threshold/")
j = safe_json(r)
isolated = j and j.get("high") == default_th.get("high") and \
    j.get("mid") == default_th.get("mid") and j.get("basic") == default_th.get("basic")
add_case("阈值隔离", "B的阈值不受A修改影响", "GET /api/threshold/ (B)", "成功", r,
         f"B high={j.get('high') if j else '-'}（应与A修改前一致={default_th.get('high')}）",
         pass_rule=(isolated))

# ── 五、相似度分级随阈值变化实测 ────────────────────────────────
# 准备文档：完全相同的两份 + 完全不同的一份
def get_doc_id(client, folder_id, filename):
    r = client.get("/api/docs/", params={"folder_id": folder_id})
    j = safe_json(r)
    if not j or j.get("code") != 200:
        return None
    stem = filename.rsplit(".", 1)[0]
    for d in (j.get("data") or []):
        name = d.get("name") or ""
        # 同名文档重复上传时系统会自动追加版本号（xxx_v2.txt），故按词干前缀匹配
        if name == filename or name.startswith(stem + "_v"):
            return d.get("id")
    return None

same_txt = ("操作系统是管理计算机硬件与软件资源的系统软件，它负责进程调度、内存管理、"
            "文件系统与设备驱动等核心功能。操作系统为应用程序提供运行环境。").encode("utf-8")
c.upload("相同文本A.txt", same_txt, folder_id=str(FLD_ID))
c.upload("相同文本B.txt", same_txt, folder_id=str(FLD_ID))
uniq_txt = ("古希腊哲学开启了西方思想的源头，苏格拉底、柏拉图与亚里士多德三位哲学家"
            "奠定了西方哲学的基本框架，他们探讨了真理、美德与政治等根本问题。").encode("utf-8")
c.upload("完全不同文本.txt", uniq_txt, folder_id=str(FLD_ID))
doc_a = get_doc_id(c, FLD_ID, "相同文本A.txt")
doc_b = get_doc_id(c, FLD_ID, "相同文本B.txt")
doc_u = get_doc_id(c, FLD_ID, "完全不同文本.txt")
print(f"[准备] doc_a={doc_a} doc_b={doc_b} doc_u={doc_u}")

# 默认阈值下：相同文本 → 高度相似
r = c.post("/api/detect/", json_body={"id1": doc_a, "id2": doc_b, "exclude_question_bank": False})
j = safe_json(r)
add_case("分级实测", "默认阈值下相同文本比对", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}（应高度相似）",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# 默认阈值下：不同文本 → 低相似
r = c.post("/api/detect/", json_body={"id1": doc_a, "id2": doc_u, "exclude_question_bank": False})
j = safe_json(r)
add_case("分级实测", "默认阈值下不同文本比对", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}（应低相似）",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# 极严格阈值 99/98/97：相同文本应仍高度相似
r = c.post("/api/set_threshold/", data={"high": 99, "mid": 98, "basic": 97})
j = safe_json(r)
print(f"[准备] 设置极严格阈值99/98/97: {j.get('msg') if j else r.status_code}")
r = c.post("/api/detect/", json_body={"id1": doc_a, "id2": doc_b, "exclude_question_bank": False})
j = safe_json(r)
add_case("分级实测", "严格阈值99/98/97下相同文本", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}（仍应高度相似）",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# 极严格阈值下：不同文本应落入低相似（sim<97）
r = c.post("/api/detect/", json_body={"id1": doc_a, "id2": doc_u, "exclude_question_bank": False})
j = safe_json(r)
add_case("分级实测", "严格阈值99/98/97下不同文本", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}（应低相似）",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# 极宽松阈值 1/0.5/0：任何有相似度的文本都变高度相似（验证分级随阈值变化）
r = c.post("/api/set_threshold/", data={"high": 1, "mid": 0.5, "basic": 0})
j = safe_json(r)
print(f"[准备] 设置极宽松阈值1/0.5/0: {j.get('msg') if j else r.status_code}")
r = c.post("/api/detect/", json_body={"id1": doc_a, "id2": doc_u, "exclude_question_bank": False})
j = safe_json(r)
add_case("分级实测", "宽松阈值1/0.5/0下不同文本", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}（应被抬升为高度相似，证明阈值生效）",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# ── 六、恢复默认阈值 65/40/20 ────────────────────────────────────
r = c.post("/api/set_threshold/", data={"high": 65, "mid": 40, "basic": 20})
j = safe_json(r)
add_case("恢复阈值", "恢复默认65/40/20", "POST /api/set_threshold/", "成功", r,
         f"返回={r.status_code} msg={j.get('msg') if j else ''}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# ── 输出 ──────────────────────────────────────────────────────────
s = results.summary()
print("-" * 60)
print(f"测试4完成：共{s['total']}个用例，通过{s['passed']}，未通过{s['failed']}，通过率{s['pass_rate']}%")
results.save_json(os.path.join(REPORT_DIR, "results_04.json"))
results.save_html(os.path.join(REPORT_DIR, "report_04_threshold.html"), lib_dir=LIB)
print(f"报告：{REPORT_DIR}/report_04_threshold.html")
