# -*- coding: utf-8 -*-
"""并发性能测试：复现论文表 7-8 的三个场景，在当前系统（v3 模型 + 自适应权重）下重测。

场景（与论文 7.7 节一致）：
    1) 只读混合并发 —— 登录/文档列表/记录列表混合读取；
    2) TextCNN 两两查重 —— 全链路：读文档、题库屏蔽、三路特征、融合、等级判定；
    3) 并发写入 —— 上传文档（触发 SQLite 写）。
"""
import os, sys, json, time, statistics
BASE = "http://127.0.0.1:8000"
import requests
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ADMIN_USER, ADMIN_PASS = "admin", "admin123"

def login(user, pwd):
    s = requests.Session()
    r = s.get(BASE + "/login/", timeout=15)
    import re
    m = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', r.text)
    s.post(BASE + "/login/", data={"username": user, "password": pwd,
           "csrfmiddlewaretoken": m.group(1) if m else s.cookies.get("csrftoken")},
           headers={"Referer": BASE + "/login/"}, timeout=15)
    return s

def timed(fn, n_threads, n_calls):
    """并发执行，返回耗时列表与错误数"""
    lat, errs = [], 0
    def one(i):
        t0 = time.perf_counter()
        try:
            fn(i)
            return (time.perf_counter() - t0) * 1000, True
        except Exception:
            return 0.0, False
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        rs = list(ex.map(one, range(n_calls)))
    for ms, ok in rs:
        if ok: lat.append(ms)
        else: errs += 1
    return lat, errs

admin = login(ADMIN_USER, ADMIN_PASS)
# 登录后 Django 会轮换 CSRF token 并 Set-Cookie 新值；后续 POST 必须实时携带
# cookie 中最新的 csrftoken（X-CSRFToken 头），否则会被 CsrfViewMiddleware 以 403 拒绝
def csrf():
    return admin.cookies.get("csrftoken", "")

HDRS = {"X-CSRFToken": None, "Referer": BASE}   # X-CSRFToken 在每次请求前实时填充

def post(url, **kw):
    HDRS["X-CSRFToken"] = csrf()
    return admin.post(url, headers=dict(HDRS), **kw)

r = admin.get(BASE + "/api/records/", params={"page": 1, "page_size": 1}, timeout=15).json()
docs = admin.get(BASE + "/api/docs/", timeout=15).json().get("data", [])
doc_ids = [d.get("id") for d in docs if d.get("id")][:2]
print(f"[准备] 记录接口 OK；可用文档 {len(doc_ids)} 份（取前 2 份做两两查重）")

results = {}

# ── 场景 1：只读混合并发 ────────────────────────────────────────────────────
def read_mix(i):
    eps = ["/api/docs/", "/api/records/", "/api/model_info/", "/api/threshold/"]
    admin.get(BASE + eps[i % len(eps)], timeout=30)
lat, errs = timed(read_mix, 8, 60)
results["只读混合并发"] = dict(n=len(lat), errs=errs,
    mean=round(statistics.mean(lat), 1) if lat else None,
    p95=round(sorted(lat)[int(len(lat)*0.95)-1], 1) if lat else None,
    qps=round(len(lat)/ (sum(lat)/1000) , 1) if lat else None)
print(f"[1] 只读混合并发（8 线程 × 60）: 均值 {results['只读混合并发']['mean']}ms  "
      f"P95 {results['只读混合并发']['p95']}ms  QPS {results['只读混合并发']['qps']}  错误 {errs}")

# ── 场景 2：TextCNN 两两查重（真实链路） ────────────────────────────────────
def pair_check(i):
    if len(doc_ids) < 2:
        return
    # 修正：原请求 /api/compare/ 在路由中不存在（404），测得的是 404 延迟而非
    # 查重耗时；现改为真实两两比对接口 /api/detect/（掩码+三路特征+融合+写库）
    post(BASE + "/api/detect/", json={"id1": doc_ids[0], "id2": doc_ids[1]},
         timeout=60)
if doc_ids and len(doc_ids) >= 2:
    lat2, errs2 = timed(pair_check, 4, 12)
    results["两两查重"] = dict(n=len(lat2), errs=errs2,
        mean=round(statistics.mean(lat2), 1) if lat2 else None,
        p95=round(sorted(lat2)[int(len(lat2)*0.95)-1], 1) if lat2 else None,
        qps=round(len(lat2)/(sum(lat2)/1000), 1) if lat2 else None)
    print(f"[2] 两两查重（4 线程 × 12）: 均值 {results['两两查重']['mean']}ms  "
          f"P95 {results['两两查重']['p95']}ms  QPS {results['两两查重']['qps']}  错误 {errs2}")
else:
    print("[2] 文档不足，跳过两两查重")
    results["两两查重"] = dict(n=0, errs=0, mean=None, p95=None, qps=None, note="库内文档不足")

# ── 场景 3：并发写入（上传文档） ─────────────────────────────────────────────
def upload(i):
    files = {"file": (f"perf_{i}.txt", ("性能测试文档" * 60).encode("utf-8"), "text/plain")}
    # 修正：原请求 /api/docs/upload/ 在路由中不存在（404）；现改为真实上传接口
    post(BASE + "/api/upload/", files=files, timeout=60)
lat3, errs3 = timed(upload, 4, 8)
results["并发写入"] = dict(n=len(lat3), errs=errs3,
    mean=round(statistics.mean(lat3), 1) if lat3 else None,
    p95=round(sorted(lat3)[int(len(lat3)*0.95)-1], 1) if lat3 else None,
    qps=round(len(lat3)/(sum(lat3)/1000), 1) if lat3 else None)
print(f"[3] 并发写入（4 线程 × 8）: 均值 {results['并发写入']['mean']}ms  "
      f"P95 {results['并发写入']['p95']}ms  错误 {errs3}")

json.dump({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results},
          open(os.path.join(HERE, "并发性能结果.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n[落盘] evaluation/tests/并发性能结果.json")
