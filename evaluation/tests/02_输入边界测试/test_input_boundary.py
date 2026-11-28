# -*- coding: utf-8 -*-
"""
测试套件 02：输入与边界测试
============================
目标：验证上传大小限制、文件类型限制、空/空白/超长/特殊文件名、
     以及极端文本比对场景下系统是否稳定（不崩溃、不产生500）
方式：纯黑盒 HTTP，不修改系统
输出：results_02.json + report_02_input.html
"""
import os
import sys
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "_common"))
from http_client import Client, TestCase, ResultSet, safe_json  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(os.path.dirname(BASE_DIR), "_report")
LIB = "../_report/lib/echarts.min.js"
TEMP_DIR = os.path.join(BASE_DIR, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

TS = datetime.datetime.now().strftime("%m%d%H%M")
PASS = "123456aA"
U_NAME = f"tin_{TS}"

results = ResultSet("测试2 输入与边界测试（稳定性）", "02_input")


def add_case(group, name, method_url, expect, resp, detail="", pass_rule=None):
    c = TestCase(group, name, method_url, method_url, expect)
    c.finish(resp.status_code if resp is not None else None,
             resp.text if resp is not None else "", detail, pass_rule)
    results.add(c)
    return c


print("=" * 60)
print("测试2 输入与边界测试")
print("=" * 60)

# ── 准备：注册账号并登录 ─────────────────────────────────────────
c = Client()
r = c.register(U_NAME, PASS, "您的学号", "20260003")
print(f"[准备] 注册 {U_NAME}: {'成功' if '注册成功' in r.text else r.text[:100]}")
r = c.login(U_NAME, PASS)
print(f"[准备] 登录: HTTP {r.status_code}")

# 创建私有文件夹（学生上传必须指定自己的文件夹）
r = c.post("/api/create_folder/", data={"name": "边界测试夹", "is_public": "false"})
j = safe_json(r)
FLD_ID = (j or {}).get("data", {}).get("id")
print(f"[准备] 测试文件夹 id={FLD_ID}")


def get_doc_id(client, folder_id, filename):
    """通过文档列表获取文档真实id（列表字段名为name）"""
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

# ── 一、上传边界 ─────────────────────────────────────────────────
# 1. 空文件（0字节）
r = c.upload("空文件.txt", b"", folder_id=str(FLD_ID))
j = safe_json(r)
# 系统已改为拒绝空文件（空文档无法提取文本，查重时语义分支会静默归零）
add_case("上传边界", "上传0字节空txt", "POST /api/upload/", "400拒绝", r,
         f"空文件上传，返回={r.status_code} msg={j.get('msg') if j else ''}",
         pass_rule=((j and j.get("code") == 400) if j else False))

# 2. 超50MB大文件（构造50.5MB，验证大小限制）
big_path = os.path.join(TEMP_DIR, "big_50mb.txt")
with open(big_path, "wb") as f:
    f.seek(int(50.5 * 1024 * 1024))
    f.write(b"x")
with open(big_path, "rb") as f:
    r = c.s.post(c.base + "/api/upload/", files={"file": ("大文件50MB.txt", f)},
                 data={"folder_id": str(FLD_ID)}, headers=c._headers(), timeout=120)
j = safe_json(r)
add_case("上传边界", "上传50.5MB大文件", "POST /api/upload/", "拒绝400", r,
         f"应触发大小限制，返回={r.status_code} msg={j.get('msg') if j else ''}")

# 3. 非支持格式 .exe
r = c.upload("恶意程序.exe", b"MZ\x90\x00exe-content".ljust(64, b"\x00"), folder_id=str(FLD_ID))
j = safe_json(r)
add_case("上传边界", "上传.exe文件", "POST /api/upload/", "拒绝400", r,
         f"应触发类型限制，返回={r.status_code} msg={j.get('msg') if j else ''}")

# 4. 伪装图片 .png
r = c.upload("假图片.png", b"\x89PNG\r\n\x1a\nfake-png".ljust(128, b"\x00"), folder_id=str(FLD_ID))
j = safe_json(r)
add_case("上传边界", "上传.png文件", "POST /api/upload/", "拒绝400", r,
         f"应触发类型限制，返回={r.status_code} msg={j.get('msg') if j else ''}")

# 5. 正常中文文档
normal_txt = ("机器学习是人工智能的核心研究领域，主要研究如何从数据中自动学习规律。"
              "监督学习需要标注数据，无监督学习则从无标注数据中发现结构。"
              "深度学习通过多层神经网络进行特征学习，卷积神经网络适用于图像处理，"
              "循环神经网络适用于序列数据。模型训练完成后需要进行评估与调优。").encode("utf-8")
r = c.upload("正常中文作业.txt", normal_txt, folder_id=str(FLD_ID))
j = safe_json(r)
doc_normal = get_doc_id(c, FLD_ID, "正常中文作业.txt")
add_case("上传边界", "上传正常中文文档", "POST /api/upload/", "成功", r,
         f"doc_id={doc_normal}")

# 6. 纯空白文件
r = c.upload("空白文档.txt", b"   \n\t  \n   ", folder_id=str(FLD_ID))
j = safe_json(r)
doc_blank = get_doc_id(c, FLD_ID, "空白文档.txt")
add_case("上传边界", "上传纯空白文档", "POST /api/upload/", "成功", r,
         f"doc_id={doc_blank}（观察空内容处理）")

# 7. 超长文本（200KB）
long_txt = ("这是一个用于测试系统稳定性的超长文本。" * 8000).encode("utf-8")
try:
    r = c.upload("超长文本200KB.txt", long_txt, folder_id=str(FLD_ID))
    j = safe_json(r)
    doc_long = get_doc_id(c, FLD_ID, "超长文本200KB.txt")
    add_case("上传边界", "上传200KB超长文本", "POST /api/upload/", "成功", r,
             f"doc_id={doc_long}（观察截断/性能）")
except Exception as e:
    c0 = TestCase("上传边界", "上传200KB超长文本", "POST /api/upload/", "成功")
    c0.finish(599, f"异常{type(e).__name__}: {e}",
              f"200KB上传异常/超时（性能风险）", pass_rule=False)
    results.add(c0)
    doc_long = None

# 8. 特殊文件名（空格/括号/中文/引号）
r = c.upload('特殊 名(1)"号".txt', normal_txt, folder_id=str(FLD_ID))
j = safe_json(r)
add_case("上传边界", "上传特殊文件名", "POST /api/upload/", "成功", r,
         f"文件名含空格/括号/引号，返回={r.status_code} msg={j.get('msg') if j else ''}")

# 9. 中文乱码编码文件（GBK字节伪装UTF-8）
garbled = "测试乱码文本内容".encode("gbk")
r = c.upload("乱码编码.txt", garbled, folder_id=str(FLD_ID))
j = safe_json(r)
doc_garbled = get_doc_id(c, FLD_ID, "乱码编码.txt")
add_case("上传边界", "上传GBK乱码编码文件", "POST /api/upload/", "成功", r,
         f"doc_id={doc_garbled}（观察解析容错）")

# ── 二、比对边界（使用已上传文档）───────────────────────────────
# 准备：再上传一份与 normal 完全相同的文本 + 一份完全不同主题的文本
r = c.upload("相同内容副本.txt", normal_txt, folder_id=str(FLD_ID))
j = safe_json(r)
doc_same = get_doc_id(c, FLD_ID, "相同内容副本.txt")

diff_txt = ("量子计算利用量子比特的叠加与纠缠特性进行信息处理，"
            "与传统计算机使用二进制比特不同，量子计算机能够并行处理海量状态。"
            "中国的量子计算研究近年来取得了显著进展。").encode("utf-8")
r = c.upload("完全不同主题.txt", diff_txt, folder_id=str(FLD_ID))
j = safe_json(r)
doc_diff = get_doc_id(c, FLD_ID, "完全不同主题.txt")
print(f"[准备] doc_normal={doc_normal} doc_same={doc_same} doc_diff={doc_diff} doc_blank={doc_blank} doc_long={doc_long}")

# 2.1 全同文本比对
r = c.post("/api/detect/", json_body={"id1": doc_normal, "id2": doc_same,
                                     "exclude_question_bank": False})
j = safe_json(r)
add_case("比对边界", "完全相同文本比对", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# 2.2 完全不同文本比对
r = c.post("/api/detect/", json_body={"id1": doc_normal, "id2": doc_diff,
                                     "exclude_question_bank": False})
j = safe_json(r)
add_case("比对边界", "完全不同主题比对", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# 2.3 空白文档 vs 正常文档
r = c.post("/api/detect/", json_body={"id1": doc_blank, "id2": doc_normal,
                                     "exclude_question_bank": False})
j = safe_json(r)
add_case("比对边界", "空白文档vs正常文档", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}（观察空文本处理）",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# 2.4 超长文档 vs 超长文档（大timeout探测，捕获超时记录为性能发现）
if doc_long:
    try:
        r = c.post("/api/detect/", json_body={"id1": doc_long, "id2": doc_long,
                                             "exclude_question_bank": False}, timeout=180)
        j = safe_json(r)
        add_case("比对边界", "超长文档自比对", "POST /api/detect/", "成功", r,
                 f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}（观察固定长度截断）",
                 pass_rule=(r.status_code == 200 and j and j.get("code") == 200))
    except Exception as e:
        c0 = TestCase("比对边界", "超长文档自比对", "POST /api/detect/", "/api/detect/", "成功")
        c0.finish(599, f"异常{type(e).__name__}: {e}",
                  f"超长文档比对超时/异常（性能风险，耗时>180s）", pass_rule=False)
        results.add(c0)

# 2.5 空白 vs 空白
r = c.post("/api/detect/", json_body={"id1": doc_blank, "id2": doc_blank,
                                     "exclude_question_bank": False})
j = safe_json(r)
add_case("比对边界", "空白文档vs空白文档", "POST /api/detect/", "成功", r,
         f"sim={j.get('similarity') if j else '-'} level={j.get('level') if j else '-'}",
         pass_rule=(r.status_code == 200 and j and j.get("code") == 200))

# ── 三、参数边界 ─────────────────────────────────────────────────
# 3.1 不存在的文档ID比对
r = c.post("/api/detect/", json_body={"id1": 999999, "id2": doc_normal,
                                     "exclude_question_bank": False})
j = safe_json(r)
add_case("参数边界", "不存在的文档ID比对", "POST /api/detect/", "404", r,
         f"返回={r.status_code} msg={j.get('msg') if j else ''}")

# 3.2 缺少参数
r = c.post("/api/detect/", json_body={"id1": doc_normal})
j = safe_json(r)
add_case("参数边界", "缺少id2参数比对", "POST /api/detect/", "400", r,
         f"返回={r.status_code} msg={j.get('msg') if j else ''}")

# 3.3 folder_id 传非数字
r = c.get("/api/docs/", params={"folder_id": "abc"})
j = safe_json(r)
add_case("参数边界", "folder_id传非数字", "GET /api/docs/?folder_id=abc", "成功", r,
         f"返回={r.status_code}，不崩溃即可", pass_rule=(r.status_code != 500))

# 3.4 超长文件夹名
r = c.post("/api/create_folder/", data={"name": "超" * 300, "is_public": "false"})
j = safe_json(r)
add_case("参数边界", "超长文件夹名(600字)", "POST /api/create_folder/", "成功", r,
         f"返回={r.status_code} msg={j.get('msg') if j else ''}（观察长度限制）")

# ── 输出 ──────────────────────────────────────────────────────────
s = results.summary()
print("-" * 60)
print(f"测试2完成：共{s['total']}个用例，通过{s['passed']}，未通过{s['failed']}，通过率{s['pass_rate']}%")
results.save_json(os.path.join(REPORT_DIR, "results_02.json"))
results.save_html(os.path.join(REPORT_DIR, "report_02_input.html"), lib_dir=LIB)
print(f"报告：{REPORT_DIR}/report_02_input.html")
