# -*- coding: utf-8 -*-
"""逐步调试学生账号的注册/登录/建文件夹链路"""
import sys, time
sys.path.insert(0, r"D:\TxtCNN\evaluation\tests")
from _common.http_client import Client
import requests

B = "http://127.0.0.1:8000"
u = "dbg3_" + time.strftime("%H%M%S")
pwd = "FnTest@2026"

c = Client()
r = c.register(u, pwd)
print(f"[1] register: HTTP {r.status_code}  含'注册成功'={'注册成功' in r.text}")
if "注册成功" not in r.text:
    # 找出页面里的错误提示
    import re
    errs = re.findall(r'class="alert[^"]*"[^>]*>([^<]+)', r.text)
    print("    错误提示:", errs[:3])

r = c.login(u, pwd)
print(f"[2] login: HTTP {r.status_code}")

r = c.s.get(B + "/api/model_info/", timeout=15)
ct = r.headers.get("content-type", "")
print(f"[3] model_info: HTTP {r.status_code}  {'JSON' if 'json' in ct else 'HTML'}")

r = c.s.post(B + "/api/create_folder/", data={"name": "调试文件夹"}, timeout=15)
ct = r.headers.get("content-type", "")
print(f"[4] create_folder(form): HTTP {r.status_code}  {'JSON' if 'json' in ct else 'HTML'}  {r.text[:120]}")

r = c.s.post(B + "/api/create_folder/", json={"name": "调试文件夹"}, timeout=15)
print(f"[5] create_folder(json): HTTP {r.status_code}  {r.text[:120]}")
