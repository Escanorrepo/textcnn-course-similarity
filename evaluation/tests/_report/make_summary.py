# -*- coding: utf-8 -*-
"""
汇总报告生成器：读取各套件 results_*.json，生成总览 index.html（ECharts）
"""
import os
import json
import datetime

REPORT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB = "lib/echarts.min.js"

FILES = [
    ("results_01.json", "01 安全权限测试", "report_01_security.html"),
    ("results_02.json", "02 输入与边界测试", "report_02_input.html"),
    ("results_03.json", "03 注入安全测试", "report_03_injection.html"),
    ("results_04.json", "04 阈值与分级测试", "report_04_threshold.html"),
    ("results_05.json", "05 功能测试", "report_05_functional.html"),
    ("results_06.json", "06 数据持久化测试", "report_06_persistence.html"),
]

data = []
for fn, title, rpt in FILES:
    path = os.path.join(REPORT_DIR, fn)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            j = json.load(f)
        s = j.get("summary", {})
        data.append({
            "title": title, "file": fn, "report": rpt,
            "total": s.get("total", 0), "passed": s.get("passed", 0),
            "failed": s.get("failed", 0), "rate": s.get("pass_rate", 0),
        })

total_all = sum(d["total"] for d in data)
passed_all = sum(d["passed"] for d in data)
failed_all = sum(d["failed"] for d in data)
rate_all = round(passed_all / total_all * 100, 1) if total_all else 0
gen_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

rows = []
for d in data:
    flag = f'<span style="color:#16a34a;font-weight:bold">{d["passed"]}</span>' if d["failed"] == 0 \
        else f'<span style="color:#b45309;font-weight:bold">{d["passed"]}</span>'
    rows.append(
        f"<tr><td>{d['title']}</td><td>{d['total']}</td><td>{flag}</td>"
        f"<td style='color:#dc2626'>{d['failed']}</td>"
        f"<td>{d['rate']}%</td>"
        f"<td><a href='{d['report']}' target='_blank'>查看报告</a></td></tr>"
    )

html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>系统黑盒测试汇总报告</title>
<script src="{LIB}"></script>
<style>
 body{{font-family:'Microsoft YaHei',sans-serif;margin:24px;background:#f6f7fb;color:#222}}
 h1{{font-size:22px}} .sub{{color:#666;font-size:13px;margin-bottom:16px}}
 .cards{{display:flex;gap:16px;margin:16px 0;flex-wrap:wrap}}
 .card{{background:#fff;border-radius:10px;padding:16px 24px;box-shadow:0 1px 4px rgba(0,0,0,.08);min-width:150px}}
 .card .num{{font-size:30px;font-weight:bold}} .ok{{color:#16a34a}} .bad{{color:#dc2626}} .warn{{color:#b45309}}
 table{{border-collapse:collapse;width:100%;background:#fff;font-size:14px}}
 th,td{{border:1px solid #e2e8f0;padding:8px 10px;text-align:left}}
 th{{background:#f1f5f9}}
 #chart{{width:100%;height:400px;margin:16px 0}}
 .note{{background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:12px 16px;margin:16px 0;font-size:13px}}
</style></head><body>
<h1>课程作业文本相似度检测系统 · 黑盒测试汇总报告</h1>
<div class="sub">生成时间：{gen_time} ｜ 测试方式：纯HTTP黑盒（未修改系统任何代码） ｜ 测试账号均为临时注册，可后台删除</div>
<div class="cards">
 <div class="card"><div class="num">{total_all}</div>总用例</div>
 <div class="card"><div class="num ok">{passed_all}</div>通过</div>
 <div class="card"><div class="num bad">{failed_all}</div>未通过/风险</div>
 <div class="card"><div class="num">{rate_all}%</div>总通过率</div>
</div>
<div id="chart"></div>
<table>
<tr><th>测试套件</th><th>用例数</th><th>通过</th><th>未通过/风险</th><th>通过率</th><th>报告</th></tr>
{''.join(rows)}
</table>
<div class="note">
<b>说明：</b>“未通过/风险”包含两类——① 系统真实缺陷/风险（详见各套件报告）；② 预期应拒绝的请求返回了非预期状态。
测试产生的数据：临时测试账号（tst_/tin_/inj_/thr_/thv_/per_ 前缀）、测试文件夹、测试文档与比对记录，可用 admin 账号在系统“用户管理”中删除测试账号，其级联数据将一并清理。
</div>
<script>
var items = {json.dumps(data)};
var chart = echarts.init(document.getElementById('chart'));
chart.setOption({{
 tooltip: {{}},
 legend: {{data:['通过','未通过/风险']}},
 xAxis: {{type:'category', data: items.map(v=>v.title), axisLabel:{{interval:0}}}},
 yAxis: {{type:'value', minInterval:1}},
 series: [
  {{name:'通过', type:'bar', stack:'t', itemStyle:{{color:'#16a34a'}}, data: items.map(v=>v.passed)}},
  {{name:'未通过/风险', type:'bar', stack:'t', itemStyle:{{color:'#dc2626'}}, data: items.map(v=>v.failed)}}
 ]
}});
</script>
</body></html>"""

with open(os.path.join(REPORT_DIR, "index.html"), "w", encoding="utf-8") as f:
    f.write(html)
print("汇总报告已生成：", os.path.join(REPORT_DIR, "index.html"))
