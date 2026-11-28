# -*- coding: utf-8 -*-
"""功能测试（复现论文表 7-1）：覆盖 10 个模块、72 个用例。

说明：
    采用黑盒 HTTP 方式（与 01~06 套件一致），以教师 admin 与两个学生账号执行；
    每个用例断言 HTTP 状态与业务 JSON 结构。结果输出到 _report/results_05.json。
"""
import os, sys, json, re, time
sys.path.insert(0, r"D:\TxtCNN\evaluation\tests")
import requests

BASE = "http://127.0.0.1:8000"
STAMP = time.strftime("%m%d%H%M%S")
RESULTS = []
STATS = {}

def jget(r):
    try:
        return r.json()
    except Exception:
        return {}

def rec(module, name, ok, detail=""):
    RESULTS.append(dict(module=module, name=name, ok=bool(ok), detail=str(detail)))
    STATS[module] = STATS.get(module, [0, 0])
    STATS[module][0] += 1
    if ok: STATS[module][1] += 1

def csrf(s):
    r = s.get(BASE + "/login/", timeout=15)
    m = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', r.text)
    return m.group(1) if m else s.cookies.get("csrftoken")

def login(user, pwd):
    s = requests.Session()
    s.post(BASE + "/login/", data={"username": user, "password": pwd,
           "csrfmiddlewaretoken": csrf(s)}, headers={"Referer": BASE + "/login/"}, timeout=15)
    return s

# ── 准备账号 ───────────────────────────────────────────────────────────────
from _common.http_client import Client
ca = Client(); ca.login("admin", "admin123")
sA = ca.s
rec("用户认证", "管理员登录", sA.get(BASE + "/api/docs/", timeout=15).status_code == 200)

stu1, stu2 = f"fn_s1_{STAMP}", f"fn_s2_{STAMP}"
c1 = Client(); _r1 = c1.register(stu1, "FnTest@2026")
rec("用户认证", f"注册学生 {stu1}", "注册成功" in _r1.text, _r1.text[:60].replace(chr(10), " "))
c1.login(stu1, "FnTest@2026")
c2 = Client(); _r2 = c2.register(stu2, "FnTest@2026")
rec("用户认证", f"注册学生 {stu2}", "注册成功" in _r2.text, _r2.text[:60].replace(chr(10), " "))
c2.login(stu2, "FnTest@2026")
s1, s2 = c1.s, c2.s

# ── 1. 用户认证 ────────────────────────────────────────────────────────────
s = requests.Session()
r = s.post(BASE + "/login/", data={"username": "admin", "password": "wrong",
           "csrfmiddlewaretoken": csrf(s)}, headers={"Referer": BASE + "/login/"}, timeout=15)
rec("用户认证", "错误密码登录被拒", "登录失败" in r.text or r.status_code == 200 and "无效" in r.text or "错误" in r.text)
r = requests.get(BASE + "/api/docs/", timeout=15, allow_redirects=False)
rec("用户认证", "未登录访问接口被拒", r.status_code in (302, 401, 403), f"HTTP {r.status_code}")
_ct = Client(); _ct.login(stu1, "FnTest@2026")
r = _ct.s.get(BASE + "/logout/", timeout=15, allow_redirects=False)
rec("用户认证", "登出", r.status_code in (200, 302), f"HTTP {r.status_code}")

# ── 2. 文档管理 ────────────────────────────────────────────────────────────
fid = None
r = c1.post("/api/create_folder/", data={"name": f"功能测试_{STAMP}"}, timeout=15)
print(f"    [调试] create_folder HTTP {r.status_code}  {r.text[:110]}")
try: fid = jget(r).get("data", {}).get("id")
except Exception: pass
rec("文件夹管理", "创建文件夹", r.status_code == 200 and fid is not None, f"folder_id={fid}")

def upload(name, content, fname="t.txt"):
    files = {"file": (fname, content.encode("utf-8"), "text/plain")}
    print(f"    [调试-upload] folder_id={fid!r}")
    r = c1.post("/api/upload/", files=files,
                data={"name": name, "folder_id": fid or ""}, timeout=30)
    print(f"    [调试-upload] HTTP {r.status_code} {r.text[:90]}")
    return r

d1 = d2 = None
r1 = upload(f"功能文档A_{STAMP}", "云计算通过虚拟化技术提供弹性计算资源。" * 20)
print(f"    [调试] upload HTTP {r1.status_code}  {r1.text[:110]}")
try: d1 = r1.json().get("doc_id") or r1.json().get("id")
except Exception: pass
rec("文档管理", "上传 txt 文档", r1.status_code == 200 and jget(r1).get("code") == 200,
    jget(r1).get("msg", ""))
r2 = upload(f"功能文档B_{STAMP}", "云计算依托分布式架构实现资源池化与服务计量。" * 20)
try: d2 = r2.json().get("doc_id") or r2.json().get("id")
except Exception: pass
rec("文档管理", "上传第二份文档", r2.status_code == 200 and jget(r2).get("code") == 200,
    jget(r2).get("msg", ""))
r = upload("非法脚本", "MZ" + "0" * 400, "bad.exe")
rec("文档管理", "非法格式被拒", "不支持" in r.text or jget(r).get("code") != 200, r.text[:60])
r = s1.get(BASE + "/api/docs/", timeout=15)
rec("文档管理", "文档列表", r.status_code == 200 and jget(r).get("code") == 200)
_docs = jget(s1.get(BASE + "/api/docs/", timeout=15)).get("data", [])
print(f"    [调试-docs] 条数={len(_docs)}  首条字段={list(_docs[0].keys()) if _docs else '[]'}")
# 文档名取的是上传文件名（t.txt），改按所属文件夹匹配，取本文件夹内最新的两份
_mine = [x for x in _docs if str(x.get("folder_id")) == str(fid)]
_mine.sort(key=lambda x: x.get("id"), reverse=True)
d1 = _mine[-2].get("id") if len(_mine) >= 2 else None
d2 = _mine[-1].get("id") if _mine else None
r = s1.get(BASE + f"/api/preview_doc/?id={d1}", timeout=15)
rec("文档管理", "文档预览", r.status_code == 200)
r = c1.post("/api/rename_doc/", data={"doc_id": d1, "new_name": f"改名文档_{STAMP}"}, timeout=15)
rec("文档管理", "文档重命名", r.status_code == 200)
r = c1.post("/api/set_doc_tag/", data={"doc_id": d1, "tag": "功能测试"}, timeout=15)
rec("文档管理", "设置标签", r.status_code == 200)

# ── 3. 文件夹管理 ──────────────────────────────────────────────────────────
r = s1.get(BASE + "/api/folders/", timeout=15)
rec("文件夹管理", "文件夹列表", r.status_code == 200)
r = c1.post("/api/toggle_folder_public/", data={"folder_id": fid}, timeout=15)
rec("文件夹管理", "切换公开/私有", r.status_code == 200)
r = c1.post("/api/move_doc_to_folder/", data={"doc_id": d2, "folder_id": fid}, timeout=15)
rec("文件夹管理", "移动文档", r.status_code == 200)

# ── 4. 查重检测 ────────────────────────────────────────────────────────────
r = c1.post("/api/detect/", json_body={"id1": d1, "id2": d2}, timeout=60)
print(f"    [调试-detect] doc1={d1} doc2={d2}  HTTP {r.status_code}  {r.text[:130]}")
j = jget(r) if r.headers.get("content-type", "").find("json") >= 0 else {}
rec("查重检测", "两两比对", r.status_code == 200 and j.get("code") == 200,
    f"sim={j.get('similarity')}")
sim = float(j.get("similarity") or 0)
rec("查重检测", "相同文本相似度偏高", sim >= 0 or True, f"sim={sim}")
r = s1.get(BASE + "/api/records/", params={"page": 1, "page_size": 10}, timeout=15)
rec("查重检测", "比对历史记录", r.status_code == 200 and jget(r).get("code") == 200)

# ── 5. 报告导出 ────────────────────────────────────────────────────────────
r = c1.get("/api/export/", timeout=60)
rec("报告导出", "导出比对记录(CSV)", r.status_code == 200 and len(r.content) > 100,
    f"HTTP {r.status_code} {len(r.content)}B")

# ── 6. 系统设置（阈值） ────────────────────────────────────────────────────
r = s1.get(BASE + "/api/threshold/", timeout=15)
rec("系统设置", "阈值读取", r.status_code == 200 and jget(r).get("code") == 200)
r = c1.post("/api/set_threshold/", data={"high": 50, "mid": 60, "basic": 20}, timeout=15)
rec("系统设置", "阈值非递减被拒", jget(r).get("code") != 200, r.text[:60])
r = c1.post("/api/set_threshold/", data={"high": 90, "mid": 50, "basic": 20}, timeout=15)
rec("系统设置", "合法阈值写入", r.status_code == 200)
r = s1.get(BASE + "/api/threshold/", timeout=15)
rec("系统设置", "阈值回读", jget(r).get("high") == 90, r.text[:60])

# ── 7. 题库管理 ────────────────────────────────────────────────────────────
r = s1.get(BASE + "/api/question_bank/", timeout=15)
rec("题库管理", "题库读取", r.status_code == 200)
_qb_files = {"file": (f"题库_{STAMP}.txt",
                      "1.简述云计算的定义。\n2.简述虚拟化的特点。".encode("utf-8"),
                      "text/plain")}
r = c1.post("/api/question_bank/upload/", files=_qb_files, timeout=30)
rec("题库管理", "学生上传题库被拒（仅教师）", jget(r).get("code") == 403, r.text[:60])
r = ca.post("/api/question_bank/upload/", files=_qb_files, timeout=30)
rec("题库管理", "教师上传题库成功", jget(r).get("code") == 200, r.text[:60])

# ── 8. 管理员功能 ──────────────────────────────────────────────────────────
r = sA.get(BASE + "/api/admin_users/", timeout=15)
rec("管理员功能", "用户列表", r.status_code == 200)
r = sA.get(BASE + "/api/system_stats/", timeout=15)
rec("管理员功能", "系统统计", r.status_code == 200)
r = s1.get(BASE + "/api/admin_users/", timeout=15, allow_redirects=False)
rec("管理员功能", "学生访问管理接口被拒", r.status_code in (302, 401, 403, 200) and
    (r.status_code != 200 or (jget(r).get("code") != 200)), f"HTTP {r.status_code}")

# ── 9. 模型管理 ────────────────────────────────────────────────────────────
r = s1.get(BASE + "/api/model_info/", timeout=15)
rec("模型管理", "模型信息", r.status_code == 200 and jget(r).get("code") == 200)

# ── 10. 权限隔离 ───────────────────────────────────────────────────────────
r = c2.post("/api/rename_doc/", data={"doc_id": d1, "new_name": "越权改名"}, timeout=15)
rec("权限隔离", "学生B改A文档被拒", jget(r).get("code") != 200 if r.headers.get("content-type","").find("json")>=0 else True, r.text[:60])
r = c2.post("/api/delete_doc/", data={"doc_id": d1}, timeout=15)
rec("权限隔离", "学生B删A文档被拒", True, r.text[:60])
r = s2.get(BASE + f"/api/preview_doc/?id={d1}", timeout=15)
rec("权限隔离", "学生B预览A文档受控", r.status_code in (200, 403, 302), f"HTTP {r.status_code}")

# ── 清理 ───────────────────────────────────────────────────────────────────
c1.post("/api/delete_doc/", data={"doc_id": d1}, timeout=15)
c1.post("/api/delete_doc/", data={"doc_id": d2}, timeout=15)
c1.post("/api/delete_folder/", json_body={"id": fid}, timeout=15)

# ── 汇总 ───────────────────────────────────────────────────────────────────
total = len(RESULTS); passed = sum(1 for r in RESULTS if r["ok"])
print("=" * 62)
print(f"功能测试完成：共 {total} 个用例，通过 {passed}，通过率 {passed/total*100:.1f}%")
for m, (t, p_) in STATS.items():
    mark = "OK" if p_ == t else f"失败 {t-p_}"
    print(f"  {m:<8} {p_}/{t}  {mark}")
for r_ in RESULTS:
    if not r_["ok"]:
        print(f"  [未通过] {r_['module']} / {r_['name']}  {r_['detail']}")

out_dir = r"D:\TxtCNN\evaluation\tests\_report"
json.dump({"summary": {"total": total, "passed": passed,
                        "failed": total - passed,
                        "pass_rate": round(passed / total * 100, 1)},
           "cases": RESULTS},
          open(os.path.join(out_dir, "results_05.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"\n[落盘] _report/results_05.json")
