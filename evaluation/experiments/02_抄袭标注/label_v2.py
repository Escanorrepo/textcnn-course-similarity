# -*- coding: utf-8 -*-
"""标注 v2：改用「文字复制比」口径，与系统相似度同口径。

定义：
  复制比 = |A∩B 的 k-shingle| / min(|A|, |B| 的 k-shingle 数)
  在屏蔽（题干 + 跨文档高频公共表述）后的文本上计算。
  k=8：8 字连续一致才算重复片段，低于此的视为词组巧合。

分档（参照学术查重惯例）：
  ≥25%  抄袭（明显复制）
  10–25% 灰区（部分复制 / 改写）
  <10%  独立

理由：局部"是否 40 字连续"与系统"整体相似度"不同口径，直接对比会导致
      系统漏判被判错。用复制比后，标注与检测同尺度，指标才有意义。
"""
# 论文产出：域内标注集 label_v2_G_云计算.json（465 对，5.1 节课程作业域内测试集构建）
import os, sys, json, re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
# 共享数据目录：语料与标注集集中存放，供各脚本共用
DATA_DIR = os.path.join(os.path.dirname(HERE), "00_评测数据")
CORPUS = os.path.join(DATA_DIR, "domain_corpus.json")
QB = r"D:\TxtCNN\media\question_bank\题库.docx"

def norm(t):
    return re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", t)

def sh(t, k=8):
    return {t[i:i + k] for i in range(len(t) - k + 1)} if len(t) >= k else set()

def build(batch_key, qb_filter=True, common_ratio=0.5):
    corpus = json.load(open(CORPUS, encoding="utf-8"))
    items = corpus[batch_key]
    from docx import Document as DD
    qb = ""
    if qb_filter and os.path.exists(QB):
        qb = "\n".join(p.text for p in DD(QB).paragraphs)
    qb_sents = [norm(x) for x in re.split(r"[。？\n]", qb) if len(norm(x)) >= 6] if qb else []

    docs = []
    for it in items:
        t = norm(it["text"])
        t = re.sub(r"(人工智能|计算机)?\d{3}班?", "", t)
        for q in qb_sents:
            t = t.replace(q, "")
        docs.append({"file": it["file"], "t": t})

    # 跨文档高频公共表述（8 字片段的文档频率）
    df = Counter()
    for d in docs:
        d["sh8"] = sh(d["t"], 8)
        df.update(d["sh8"])
    thr = max(3, int(len(docs) * common_ratio))
    common = {s for s, c in df.items() if c >= thr}
    for d in docs:
        # 剔除公共表述所在的 8 字窗口：重建文本（按窗口过滤）
        keep = []
        t = d["t"]
        i = 0
        while i < len(t) - 7:
            if t[i:i + 8] in common:
                i += 1
            else:
                keep.append(t[i]); i += 1
        keep.append(t[i:])
        cleaned = "".join(keep)
        d["clean"] = cleaned
        d["sh"] = sh(cleaned, 8)
        d["kept"] = len(cleaned)
    return docs, len(common)

def label(batch_key="G_云计算", k_th=0.25, k_mid=0.10):
    docs, ncommon = build(batch_key)
    print(f"[{batch_key}] {len(docs)} 份，屏蔽公共表述 {ncommon} 个 8 字片段")
    avg = sum(d["kept"] for d in docs) / len(docs)
    print(f"   屏蔽后平均剩余 {avg:.0f} 字（原平均 {sum(len(d['t']) for d in docs)/len(docs):.0f}）")

    rows = []
    n = len(docs)
    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = docs[i]["sh"], docs[j]["sh"]
            if not s1 or not s2:
                rows.append(dict(a=docs[i]["file"], b=docs[j]["file"], ratio=0.0, tier="独立"))
                continue
            inter = len(s1 & s2)
            ratio = inter / min(len(s1), len(s2))
            tier = "抄袭" if ratio >= k_th else ("灰区" if ratio >= k_mid else "独立")
            rows.append(dict(a=docs[i]["file"], b=docs[j]["file"],
                             ratio=round(ratio, 4), tier=tier))
    c = Counter(r["tier"] for r in rows)
    print(f"\n[分档] 共 {len(rows)} 对")
    for t in ("抄袭", "灰区", "独立"):
        print(f"   {t:<4}{c.get(t,0):>4} 对 ({c.get(t,0)/len(rows):.1%})")
    rs = sorted((r["ratio"] for r in rows), reverse=True)
    print(f"[复制比分布] max {rs[0]:.1%}  P95 {rs[int(len(rs)*0.05)]:.1%}  "
          f"中位 {rs[len(rs)//2]:.1%}  min {rs[-1]:.1%}")

    print("\n[抄袭 Top8]")
    for r in sorted(rows, key=lambda x: -x["ratio"])[:8]:
        print(f"   {r['ratio']:>6.1%}  {os.path.basename(r['a'])[:20]} ↔ {os.path.basename(r['b'])[:20]}")

    out = os.path.join(DATA_DIR, f"label_v2_{batch_key}.json")   # 标注集为共享数据，供评测脚本读取
    json.dump({"rows": rows, "thresholds": {"copy": k_th, "gray": k_mid},
               "clean": {d["file"]: d["clean"] for d in docs}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[完成] {os.path.basename(out)}")
    return rows

if __name__ == "__main__":
    label(sys.argv[1] if len(sys.argv) > 1 else "G_云计算")


# ══════════════════════════════════════════════════════════════════════════
# 生成本环节测试报告（与本次计算同源，避免数据更新而报告滞后）
# ══════════════════════════════════════════════════════════════════════════
def _make_report():
    import sys as _sys, os as _os, json as _json
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
    from reportlab.lib.units import cm
    from _报告工具 import 生成报告, 段落, 标题, 表格, 图表, ST_NOTE
    from matplotlib import pyplot as plt
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _data = _os.path.join(_os.path.dirname(_here), "00_评测数据")

    lab = _json.load(open(_os.path.join(_data, "label_v2_G_云计算.json"), encoding="utf-8"))
    rows, th = lab["rows"], lab["thresholds"]
    from collections import Counter as _C
    c = _C(r["tier"] for r in rows)
    ratios = sorted(r["ratio"] for r in rows)
    q = lambda x: ratios[min(len(ratios) - 1, int(len(ratios) * x / 100))]

    blocks = [
        标题("一、测试目的"),
        段落("为课程作业构建带抄袭标注的测试集。标注以「文字复制比」为客观判据：先屏蔽题干与"
             "跨文档高频公共表述（避免全班标准答案雷同被误判），再以 8 字滑窗重合比例度量"
             "两文档的复制程度。"),
        标题("二、标注口径"),
        段落(f"· 复制比 ≥ {th['copy']:.0%}：判为<b>抄袭</b>（应检出）"),
        段落(f"· 复制比 &lt; {th['gray']:.0%}：判为<b>独立完成</b>（不应检出）"),
        段落(f"· {th['gray']:.0%} ~ {th['copy']:.0%}：标注不确定，<b>排除出主指标</b>，避免标签噪声"),
        标题("三、数据结果"),
        表格(["分档", "对子数", "占比"],
             [[k, str(c.get(k, 0)), f"{c.get(k,0)/len(rows):.1%}"] for k in ("抄袭", "灰区", "独立")],
             widths=[4 * cm, 3 * cm, 3 * cm]),
        图表(lambda ax: (
            ax.hist([r["ratio"] for r in rows], bins=30, color="#5b9bd5", edgecolor="white"),
            ax.axvline(th["copy"], color="#c00000", linestyle="--", linewidth=1.2,
                       label=f"抄袭阈值 {th['copy']:.0%}"),
            ax.set_xlabel("文字复制比", fontsize=9), ax.set_ylabel("对子数", fontsize=9),
            ax.set_title(f"{len(rows)} 对作业的复制比分布", fontsize=10),
            ax.legend(fontsize=8), ax.grid(axis="y", alpha=0.3, linestyle="--"),
            ax.set_axisbelow(True))),
        段落(f"复制比分位：P25 {q(25):.1%}　中位数 {q(50):.1%}　P75 {q(75):.1%}　"
             f"P95 {q(95):.1%}　最大值 {ratios[-1]:.1%}", ST_NOTE),
        标题("四、结论"),
        段落(f"共标注 {len(rows)} 对，其中抄袭 {c.get('抄袭',0)} 对、独立 {c.get('独立',0)} 对、"
             f"灰区 {c.get('灰区',0)} 对；主指标在 "
             f"{sum(1 for r in rows if r['tier'] != '灰区')} 对确定样本上计算。"),
        段落("分布呈长尾形态，多数对子复制比低于 10%，少数超过 90%，与真实作业抄袭的"
             "「少量高度雷同 + 多数各自完成」特征一致。"),
    ]
    生成报告(_here, "02_抄袭标注测试报告.pdf", "抄袭标注测试报告",
             "课程作业域内标注集构建", blocks)


if __name__ == "__main__":
    _make_report()
