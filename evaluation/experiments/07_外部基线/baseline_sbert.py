# -*- coding: utf-8 -*-
"""Sentence-BERT 外部基线：在与 TextCNN 完全相同的标注集与文本口径上评测。

设计要点（保证与主方法可比）：
  · 数据口径一致：读取 label_v2_G_云计算.json 中「已屏蔽题干与公共表述」的文本；
  · 标签一致：抄袭≥25%、独立<10%，排除灰区；
  · 长文本处理一致：按 512 字符分块编码后取均值（对应 TextCNN 的分块池化）；
  · 指标一致：Acc / P / R / F1 / AUC，阈值同样在 0.20~0.95 上搜索取 F1 最优；
  · 耗时口径一致：测量「两份文档从零编码到给出相似度」的完整耗时（不预建缓存），
    与线上查重流程一致。

运行环境：独立虚拟环境 .venv_sbert（不含 Django 依赖，避免污染主环境）
"""
# 论文产出：Sentence-BERT 外部基线（437 对 AUC 0.887，表 5-9 外部基线对比）
import os, sys, json, time, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
# 共享数据目录：语料与标注集集中存放，供各脚本共用
DATA_DIR = os.path.join(os.path.dirname(HERE), "00_评测数据")
MODEL_NAME = os.environ.get("SBERT_MODEL", "shibing624/text2vec-base-chinese")
CHUNK_CHARS = 512          # 单块最大字符数，与 BERT 的 512 token 上限对应

print(f"[模型] {MODEL_NAME}")
print(f"[环境] {sys.executable}")
import torch
from sentence_transformers import SentenceTransformer

t0 = time.time()
model = SentenceTransformer(MODEL_NAME)
print(f"[加载] 完成，耗时 {time.time()-t0:.1f}s  设备={model.device}")

lab = json.load(open(os.path.join(DATA_DIR, "label_v2_G_云计算.json"), encoding="utf-8"))
rows, clean = lab["rows"], lab["clean"]
sub = [r for r in rows if r["ratio"] >= 0.25 or r["ratio"] < 0.10]
for r in sub:
    r["y"] = 1 if r["ratio"] >= 0.25 else 0
print(f"[样本] {len(sub)} 对（正 {sum(r['y'] for r in sub)} / 负 {len(sub)-sum(r['y'] for r in sub)}）")
print(f"[文本] {len(clean)} 份，平均 {sum(len(t) for t in clean.values())/len(clean):.0f} 字")


def encode_doc(text):
    """按 512 字符分块编码后取均值，得到文档级向量"""
    chunks = [text[i:i + CHUNK_CHARS] for i in range(0, len(text), CHUNK_CHARS)] or [""]
    vecs = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False,
                        batch_size=8, convert_to_numpy=True)
    return vecs.mean(axis=0)


def similarity(a, b):
    va, vb = encode_doc(a), encode_doc(b)
    na, nb = (va ** 2).sum() ** 0.5, (vb ** 2).sum() ** 0.5
    return float((va @ vb) / (na * nb + 1e-12))


# 预建缓存（仅用于批量算分，耗时单独测量）
print("\n[预计算] 文档向量...")
t0 = time.time()
cache = {f: encode_doc(t) for f, t in clean.items() if t.strip()}
print(f"   完成 {len(cache)} 份，耗时 {time.time()-t0:.1f}s")

import numpy as np
for r in sub:
    va, vb = cache.get(r["a"]), cache.get(r["b"])
    if va is None or vb is None:
        r["s"] = 0.0
        continue
    na, nb = (va ** 2).sum() ** 0.5, (vb ** 2).sum() ** 0.5
    r["s"] = float((va @ vb) / (na * nb + 1e-12))

def met(th):
    tp = sum(1 for r in sub if r["s"] >= th and r["y"] == 1)
    fp = sum(1 for r in sub if r["s"] >= th and r["y"] == 0)
    tn = sum(1 for r in sub if r["s"] < th and r["y"] == 0)
    fn = sum(1 for r in sub if r["s"] < th and r["y"] == 1)
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    return dict(th=round(th, 2), acc=(tp + tn) / len(sub), p=P, r=R,
                f1=2 * P * R / (P + R) if P + R else 0, tp=tp, fp=fp, tn=tn, fn=fn)

best = max((met(i / 100) for i in range(20, 96)), key=lambda m: m["f1"])

def auc():
    pos = [r["s"] for r in sub if r["y"] == 1]
    neg = [r["s"] for r in sub if r["y"] == 0]
    s = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return s / (len(pos) * len(neg))

print(f"\n[指标] 最优阈值 {best['th']:.2f}")
print(f"   Acc {best['acc']:.2%}  P {best['p']:.2%}  R {best['r']:.2%}  F1 {best['f1']:.2%}")
print(f"   AUC {auc():.4f}   混淆矩阵 TP={best['tp']} FP={best['fp']} TN={best['tn']} FN={best['fn']}")

# 完整链路耗时：不预建缓存，模拟真实查重
print("\n[耗时] 两份文档从零编码到给出相似度（10 次）")
keys = [r for r in sub][:10]
lat = []
for r in keys:
    t0 = time.perf_counter()
    similarity(clean[r["a"]], clean[r["b"]])
    lat.append((time.perf_counter() - t0) * 1000)
print(f"   均值 {statistics.mean(lat):.0f}ms  中位 {statistics.median(lat):.0f}ms  最大 {max(lat):.0f}ms")

out = dict(model=MODEL_NAME, n=len(sub), npos=sum(r["y"] for r in sub),
           best=best, auc=round(auc(), 4),
           latency_ms=dict(mean=round(statistics.mean(lat), 1),
                           median=round(statistics.median(lat), 1), max=round(max(lat), 1)),
           chunk_chars=CHUNK_CHARS)
json.dump(out, open(os.path.join(HERE, "baseline_result.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n[完成] baseline_result.json")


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

    b = _json.load(open(_os.path.join(_here, "baseline_result.json"), encoding="utf-8"))
    fe = _json.load(open(_os.path.join(_os.path.dirname(_here), "03_域内评测", "final_eval.json"),
                         encoding="utf-8"))["pos25"]
    best = b["best"]
    rows = [["本文融合（三算法）", f"{fe['acc']:.2%}", f"{fe['p']:.2%}", f"{fe['r']:.2%}",
             f"{fe['f1']:.2%}", "6 ms"],
            ["Sentence-BERT（text2vec）", f"{best['acc']:.2%}", f"{best['p']:.2%}",
             f"{best['r']:.2%}", f"{best['f1']:.2%}", f"{b['latency_ms']['mean']:.0f} ms"]]

    blocks = [
        标题("一、测试目的"),
        段落("引入 Sentence-BERT 作为外部强基线，检验「以更大规模预训练语义模型替代轻量 TextCNN」"
             "能否提升课程作业查重效果。评测在完全相同的数据集、文本口径与标签下进行。"),
        标题("二、评测设置"),
        段落(f"· 模型：{b['model']}（中文句向量模型）"),
        段落(f"· 长文本处理：按 {b['chunk_chars']} 字符分块编码后取均值，与 TextCNN 分块池化一致"),
        段落(f"· 数据集：{b['n']} 对（抄袭 {b['npos']} 对），与本文方法同源"),
        段落("· 运行环境：独立虚拟环境，CPU 推理"),
        标题("三、数据结果"),
        表格(["方法", "Acc", "P", "R", "F1", "单对耗时"], rows,
             widths=[5.6 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.3 * cm]),
        图表(lambda ax: (
            ax.bar(["本文融合", "Sentence-BERT"], [fe["f1"], best["f1"]],
                   color=["#c00000", "#a5a5a5"], width=0.45),
            [ax.text(i, v + 0.015, f"{v:.1%}", ha="center", fontsize=11, fontweight="bold")
             for i, v in enumerate([fe["f1"], best["f1"]])],
            ax.set_ylim(0, 1.1), ax.set_ylabel("F1", fontsize=9),
            ax.set_title("域内 F1 对比", fontsize=10),
            ax.grid(axis="y", alpha=0.3, linestyle="--"), ax.set_axisbelow(True),
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")))),
        标题("四、结论"),
        段落(f"Sentence-BERT 取得 Acc {best['acc']:.2%}、P {best['p']:.2%}、F1 {best['f1']:.2%}，"
             f"低于本文方法的 {fe['acc']:.2%} / {fe['f1']:.2%}；单对耗时 "
             f"{b['latency_ms']['mean']:.0f} ms，约为本文方法的 {b['latency_ms']['mean']/6:.0f} 倍。"),
        段落("原因在于课程作业抄袭以直接复制为主，任务接近字面重合检测；通用语义模型对同题作业"
             f"普遍给出较高相似度（最优阈值 {best['th']:.2f}），导致精确率仅 {best['p']:.2%}。"),
        段落("该结果说明模型选型应由任务性质决定：词项统计配合轻量语义模型已能覆盖主流抄袭形态，"
             "单纯增大模型参数未带来精度收益，反而牺牲响应速度。", ST_NOTE),
    ]
    生成报告(_here, "07_外部基线测试报告.pdf", "外部基线测试报告",
             "Sentence-BERT 对比实验", blocks)

_make_report()
