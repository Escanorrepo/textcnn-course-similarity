# -*- coding: utf-8 -*-
"""
公共HTTP客户端库：黑盒测试专用
================================
- 通过 HTTP 访问系统，不修改系统任何代码/配置
- 封装：CSRF 获取、登录、注册、GET/POST（表单/JSON/文件上传）
- 封装：测试用例结果记录器（用于生成报告）
"""
import json
import requests

BASE = "http://127.0.0.1:8000"


# ── 测试用例结果记录器 ─────────────────────────────────────────────
class TestCase:
    """单个测试用例结果"""

    def __init__(self, group, name, method, url, expect):
        self.group = group
        self.name = name
        self.method = method
        self.url = url
        self.expect = expect          # 预期描述（含关键词）
        self.status = None            # HTTP 状态码
        self.resp_text = ""           # 响应文本（截断）
        self.detail = ""              # 补充说明
        self.passed = None            # True/False

    def finish(self, status, resp_text, detail="", pass_rule=None):
        self.status = status
        self.resp_text = self._normalize(resp_text)[:600]
        self.detail = detail
        if pass_rule is not None:
            self.passed = bool(pass_rule)
        else:
            self.passed = self._default_pass()
        return self

    @staticmethod
    def _normalize(text):
        """将响应文本规范化：JSON中的\\uXXXX转义还原为中文，便于关键词判定"""
        if not text:
            return ""
        try:
            obj = json.loads(text)
            if isinstance(obj, (dict, list)):
                return json.dumps(obj, ensure_ascii=False)
        except Exception:
            pass
        return text

    def _default_pass(self):
        """默认判定规则：按预期关键词匹配"""
        e = str(self.expect)
        if "403" in e or "越权" in e:
            # 预期越权被拒：403 / 302跳登录 / 业务码400/403/404 / 无权/仅/不存在
            return self.status in (403, 302, 400, 404) or \
                '"code": 403' in self.resp_text or '"code": 400' in self.resp_text or \
                '"code": 404' in self.resp_text or "无权" in self.resp_text or \
                "仅" in self.resp_text or "不存在" in self.resp_text or \
                "不允许" in self.resp_text
        if "404" in e:
            return self.status == 404 or '"code": 404' in self.resp_text or \
                "不存在" in self.resp_text or "无权" in self.resp_text
        if "400" in e or "非法" in e:
            return self.status == 400 or '"code": 400' in self.resp_text or \
                "不合法" in self.resp_text or "仅支持" in self.resp_text
        if "成功" in e or "200" in e:
            return self.status == 200 and '"code": 200' in self.resp_text
        if "302" in e:
            return self.status == 302
        return True

    def to_dict(self):
        return {
            "group": self.group, "name": self.name, "method": self.method,
            "url": self.url, "expect": self.expect, "status": self.status,
            "resp": self.resp_text, "detail": self.detail, "passed": self.passed,
        }


class ResultSet:
    """测试结果集合：收集用例 + 输出JSON + 生成HTML报告"""

    def __init__(self, title, suite_name):
        self.title = title
        self.suite = suite_name
        self.cases = []

    def add(self, case):
        self.cases.append(case)
        return case

    def summary(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c.passed)
        failed = total - passed
        return {"total": total, "passed": passed, "failed": failed,
                "pass_rate": round(passed / total * 100, 1) if total else 0}

    def save_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"suite": self.suite, "title": self.title,
                       "summary": self.summary(),
                       "cases": [c.to_dict() for c in self.cases]},
                      f, ensure_ascii=False, indent=2)
        return path

    def save_html(self, path, lib_dir=None):
        """生成带 ECharts 图表的 HTML 报告"""
        s = self.summary()
        rows = []
        for i, c in enumerate(self.cases, 1):
            flag = '<span style="color:#16a34a;font-weight:bold">通过</span>' if c.passed \
                else '<span style="color:#dc2626;font-weight:bold">不通过</span>'
            rows.append(
                f"<tr><td>{i}</td><td>{c.group}</td><td>{c.name}</td>"
                f"<td>{c.method} {c.url}</td><td>{c.expect}</td>"
                f"<td>{c.status}</td><td>{flag}</td>"
                f"<td><code>{c.resp_text[:200]}</code></td>"
                f"<td>{c.detail}</td></tr>"
            )
        echarts_src = lib_dir if lib_dir else "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"
        html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{self.title}</title>
<script src="{echarts_src}"></script>
<style>
 body{{font-family:'Microsoft YaHei',sans-serif;margin:24px;background:#f6f7fb;color:#222}}
 h1{{font-size:22px}} h2{{font-size:17px;color:#444}}
 .cards{{display:flex;gap:16px;margin:16px 0}}
 .card{{background:#fff;border-radius:10px;padding:16px 24px;box-shadow:0 1px 4px rgba(0,0,0,.08);min-width:150px}}
 .card .num{{font-size:30px;font-weight:bold}} .ok{{color:#16a34a}} .bad{{color:#dc2626}}
 table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px}}
 th,td{{border:1px solid #e2e8f0;padding:6px 8px;text-align:left;vertical-align:top}}
 th{{background:#f1f5f9}} td code{{word-break:break-all;color:#0f766e}}
 #chart{{width:100%;height:360px;margin:16px 0}}
</style></head><body>
<h1>{self.title}</h1>
<div class="cards">
 <div class="card"><div class="num">{s['total']}</div>用例总数</div>
 <div class="card"><div class="num ok">{s['passed']}</div>通过</div>
 <div class="card"><div class="num bad">{s['failed']}</div>未通过</div>
 <div class="card"><div class="num">{s['pass_rate']}%</div>通过率</div>
</div>
<div id="chart"></div>
<table><tr><th>#</th><th>分组</th><th>用例名</th><th>请求</th><th>预期</th><th>HTTP</th><th>结果</th><th>响应</th><th>说明</th></tr>
{''.join(rows)}
</table>
<script>
var summary = {json.dumps(s)};
var cases = {json.dumps([{"name": c.name, "passed": c.passed, "group": c.group} for c in self.cases])};
var byGroup = {{}};
cases.forEach(function(c){{byGroup[c.group] = byGroup[c.group] || {{pass:0,fail:0}}; c.passed ? byGroup[c.group].pass++ : byGroup[c.group].fail++;}});
var chart = echarts.init(document.getElementById('chart'));
chart.setOption({{
 tooltip: {{}},
 legend: {{data:['通过','未通过']}},
 xAxis: {{type:'category', data:Object.keys(byGroup), axisLabel:{{interval:0}}}},
 yAxis: {{type:'value', minInterval:1}},
 series: [
   {{name:'通过', type:'bar', stack:'t', itemStyle:{{color:'#16a34a'}}, data:Object.values(byGroup).map(v=>v.pass)}},
   {{name:'未通过', type:'bar', stack:'t', itemStyle:{{color:'#dc2626'}}, data:Object.values(byGroup).map(v=>v.fail)}}
 ]
}});
</script>
</body></html>"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path


# ── HTTP 客户端 ─────────────────────────────────────────────────────
class Client:
    """带会话与CSRF的HTTP客户端"""

    def __init__(self, base=BASE):
        self.base = base
        self.s = requests.Session()
        self.csrftoken = ""
        self.username = ""
        self.ensure_csrf()

    def ensure_csrf(self):
        # 直接读取会话 cookie 中的最新 csrftoken：
        # 登录成功后 Django 会轮换 CSRF token 并通过 Set-Cookie 下发，
        # 若此时再 GET /login/（已登录会重定向），将拿不到新 token，
        # 导致登录后的 POST 全部 403（CSRF token missing）。
        self.csrftoken = self.s.cookies.get("csrftoken", "")
        if not self.csrftoken:
            try:
                self.s.get(self.base + "/login/", timeout=10)
                self.csrftoken = self.s.cookies.get("csrftoken", "")
            except Exception:
                self.csrftoken = ""

    def _headers(self):
        return {"X-CSRFToken": self.csrftoken, "Referer": self.base + "/"}

    # 注册（POST表单）
    def register(self, username, password, question="密保问题", answer="答案"):
        self.ensure_csrf()
        data = {"username": username, "password": password, "confirm": password,
                "security_question": question, "security_answer": answer,
                "csrfmiddlewaretoken": self.csrftoken}
        return self.s.post(self.base + "/register/", data=data,
                           headers=self._headers(), allow_redirects=False, timeout=15)

    # 登录（POST表单，成功返回302跳首页）
    def login(self, username, password):
        self.ensure_csrf()
        data = {"username": username, "password": password,
                "csrfmiddlewaretoken": self.csrftoken}
        r = self.s.post(self.base + "/login/", data=data,
                        headers=self._headers(), allow_redirects=False, timeout=15)
        if r.status_code == 302:
            self.username = username
        return r

    def logout(self):
        try:
            return self.s.get(self.base + "/logout/", timeout=10)
        except Exception:
            return None

    # 通用请求
    def request(self, method, path, data=None, json_body=None, files=None,
                params=None, timeout=40):
        self.ensure_csrf()
        url = self.base + path
        if method.upper() == "GET":
            return self.s.get(url, headers=self._headers(), params=params,
                              timeout=timeout)
        return self.s.post(url, data=data, json=json_body, files=files,
                           params=params, headers=self._headers(), timeout=timeout)

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, data=None, json_body=None, files=None, **kw):
        return self.request("POST", path, data=data, json_body=json_body,
                            files=files, **kw)

    # 上传文档（POST multipart，接口为csrf_exempt）
    def upload(self, filename, content_bytes, folder_id=""):
        files = {"file": (filename, content_bytes)}
        data = {"folder_id": folder_id}
        return self.s.post(self.base + "/api/upload/", files=files, data=data,
                           headers=self._headers(), timeout=60)


def safe_json(resp):
    """尝试解析JSON响应"""
    try:
        return resp.json()
    except Exception:
        return None
