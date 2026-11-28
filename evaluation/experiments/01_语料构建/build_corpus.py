# -*- coding: utf-8 -*-
"""批量提取作业域数据文本，按批次分组，统计有效性。
输出：../00_评测数据/domain_corpus.json（供后续标注与评测使用）
"""
# 论文产出：域内语料 domain_corpus.json（第 5 章域内实验的数据基础）
import os, sys, json, time
sys.path.insert(0, r"D:\TxtCNN")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()
from check_system.doc_parser import extract_file_text

BASE = r"D:\TxtCNN\data\domain_data"
MEDIA = r"D:\TxtCNN\media"
# 共享数据目录：语料供标注与评测脚本共用
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "00_评测数据")
OUT = os.path.join(DATA_DIR, "domain_corpus.json")

# 批次定义：(批次名, 根目录, 是否递归, 排除子目录)
BATCHES = [
    ("A_231", os.path.join(BASE, "2026.4.7-人工智能", "2026.4.7人工智能231")),
    ("B_232", os.path.join(BASE, "2026.4.7-人工智能", "2026.4.7-人工智能232")),
    ("C_233", os.path.join(BASE, "2026.4.7-人工智能", "2026.4.8人工智能233")),
    ("D_255", os.path.join(BASE, "人工智能255")),
    ("E_练习0317", os.path.join(BASE, "人工智能255-课堂练习0317")),
    ("F_项目5", os.path.join(BASE, "项目5")),
    ("G_云计算", MEDIA),
]
EXTS = (".doc", ".docx", ".wps")

corpus, stat = {}, []
t0 = time.time()
for name, root in BATCHES:
    if not os.path.isdir(root):
        print(f"[跳过] {name}: 目录不存在 {root}"); continue
    files = []
    for r, dirs, fs in os.walk(root):
        # 云计算批次只取 media 根目录下的作业，排除题库与子目录
        if name == "G_云计算" and r != root:
            continue
        for f in fs:
            if f.lower().endswith(EXTS):
                files.append(os.path.join(r, f))
    files.sort()
    items, fail = [], 0
    for p in files:
        try:
            t = extract_file_text(p)
        except Exception:
            t = None
        if not t or len(t.strip()) < 100:
            fail += 1
            continue
        items.append({"file": os.path.relpath(p, root), "path": p,
                      "chars": len(t), "text": t})
    corpus[name] = items
    lens = [i["chars"] for i in items]
    n = len(items)
    pairs = n * (n - 1) // 2 if n > 1 else 0
    stat.append((name, len(files), n, fail, pairs,
                 (sum(lens) // n) if lens else 0, min(lens) if lens else 0, max(lens) if lens else 0))
    print(f"[{name}] 文件{len(files)} 有效{n} 失败{fail} 可组对{pairs} 平均{stat[-1][5]}字")

json.dump(corpus, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
tot_n = sum(s[2] for s in stat); tot_p = sum(s[4] for s in stat)

print("\n" + "=" * 78)
print(f"{'批次':<14}{'文件':>6}{'有效':>6}{'失败':>6}{'可组对':>8}{'均长':>8}{'最短':>7}{'最长':>7}")
for s in stat:
    print(f"{s[0]:<14}{s[1]:>6}{s[2]:>6}{s[3]:>6}{s[4]:>8}{s[5]:>8}{s[6]:>7}{s[7]:>7}")
print(f"{'合计':<14}{sum(s[1] for s in stat):>6}{tot_n:>6}{sum(s[3] for s in stat):>6}{tot_p:>8}")
print(f"\n耗时 {time.time()-t0:.1f}s  已存 {OUT}")
print(f"体积 {os.path.getsize(OUT)/1024/1024:.1f} MB")


# ══════════════════════════════════════════════════════════════════════════
# 生成本环节测试报告（与本次计算同源，避免数据更新而报告滞后）
# ══════════════════════════════════════════════════════════════════════════
def _make_report():
    from matplotlib import pyplot as plt
    import sys as _sys, os as _os, json as _json
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
    from reportlab.lib.units import cm
    from _报告工具 import 生成报告, 段落, 标题, 表格, 图表, ST_NOTE
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _data = _os.path.join(_os.path.dirname(_here), "00_评测数据")

    corpus = _json.load(open(_os.path.join(_data, "domain_corpus.json"), encoding="utf-8"))
    name_map = {"A_231": "人工智能231班", "B_232": "人工智能232班", "C_233": "人工智能233班",
                "D_255": "人工智能255班（知识总结）", "E_练习0317": "人工智能255班（课堂练习）",
                "F_项目5": "项目五（朴素贝叶斯）", "G_云计算": "人工智能255班（云计算作业）"}
    rows, labels, counts = [], [], []
    for k, items in corpus.items():
        n = len(items)
        avg = sum(i["chars"] for i in items) / n if n else 0
        rows.append([name_map.get(k, k), str(n), f"{avg:.0f}", str(n * (n - 1) // 2)])
        labels.append(name_map.get(k, k)); counts.append(n)

    blocks = [
        标题("一、测试目的"),
        段落("从「domain_data」（原作业域数据）目录批量提取课程作业文本，按命题批次分组，统计各批次可用文档数"
             "与可构成的对照对数量，为后续抄袭标注与域内评测提供数据基础。"),
        标题("二、数据结果"),
        表格(["批次", "有效文档", "平均字数", "可组对"], rows,
             widths=[6.2 * cm, 2.6 * cm, 2.8 * cm, 2.6 * cm]),
        图表(lambda ax: (
            ax.barh(range(len(labels)), counts, color="#4a7ebb", height=0.6),
            ax.set_yticks(range(len(labels))),
            ax.set_yticklabels(labels, fontsize=8),
            ax.set_xlabel("有效文档数", fontsize=9),
            ax.set_title("各批次可提取文本的作业数量", fontsize=10),
            ax.invert_yaxis(), ax.grid(axis="x", alpha=0.3, linestyle="--"),
            ax.set_axisbelow(True))),
        标题("三、说明"),
        段落("· 部分批次（231/232/233 班）的作业以图片形式提交，docx 内仅含截图而无文字层，"
             "无法参与文本查重，已剔除，不计入上表。"),
        段落("· 批次间命题不同，不可跨批次两两比对，评测须在批次内进行。"),
        标题("四、结论"),
        段落(f"共获取有效课程作业 <b>{sum(counts)}</b> 份。其中「云计算作业」批次命题统一、"
             "文本完整，作为域内评测的主数据集；其余批次可用于跨作业类型的稳健性验证。"),
    ]
    生成报告(_here, "01_语料构建测试报告.pdf", "语料构建测试报告",
             "作业文本提取与批次统计", blocks)

_make_report()
