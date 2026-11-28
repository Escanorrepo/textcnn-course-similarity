# -*- coding: utf-8 -*-
"""固定权重的 5 折交叉验证：验证系统实际配置（0.45/0.40/0.15）的泛化表现。

与 cv5_test.py 的区别：
    权重不在折内搜索，而是固定为系统的实际配置，仅阈值在训练折上标定。
    这样得到的指标才与线上系统、论文描述一致。
    同时保留「折内搜索最优权重」作为上界参照。
"""
# 论文产出：固定权重 5 折交叉验证（Acc 99.37%±1.26，第 5 章泛化性验证）
import os, sys, json, random
sys.path.insert(0, r"D:\TxtCNN")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()

import torch, statistics as stx
from collections import Counter
from check_system.views import common
from check_system.views.detect import FUSION_WEIGHTS
from check_system.text_preprocess import seg_text, filter_stopwords
from check_system.similarity import calc_tfidf_similarity, calc_cosine_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
# 共享数据目录：语料与标注集集中存放，供各脚本共用
DATA_DIR = os.path.join(os.path.dirname(HERE), "00_评测数据")
lab = json.load(open(os.path.join(DATA_DIR, "label_v2_G_云计算.json"), encoding="utf-8"))
rows, clean = lab["rows"], lab["clean"]
sub = [r for r in rows if r["ratio"] >= 0.25 or r["ratio"] < 0.10]
for r in sub:
    r["y"] = 1 if r["ratio"] >= 0.25 else 0

common.model = None
common.load_model()
sem, st = {}, {}
for f, t in clean.items():
    sem[f] = common.extract_feature(t) if t.strip() else None
    w = filter_stopwords(seg_text(t))
    st[f] = (w, Counter(w))
for r in sub:
    a, b = r["a"], r["b"]
    fa, fb = sem.get(a), sem.get(b)
    r["sem"] = float(torch.nn.functional.cosine_similarity(
        torch.tensor(fa).unsqueeze(0), torch.tensor(fb).unsqueeze(0), dim=1).item()) \
        if fa is not None and fb is not None else 0.0
    wa, ca = st[a]; wb, cb = st[b]
    aw = set(ca) | set(cb)
    r["freq"] = calc_cosine_similarity([ca.get(x, 0) for x in aw], [cb.get(x, 0) for x in aw]) if aw else 0.0
    r["tfidf"] = calc_tfidf_similarity(wa, wb) if wa and wb else 0.0

docs = sorted({r["a"] for r in sub} | {r["b"] for r in sub})
random.seed(42)
random.shuffle(docs)
fold_of = {d: i % 5 for i, d in enumerate(docs)}
for r in sub:
    r["fold"] = fold_of[r["a"]]

W = (FUSION_WEIGHTS["semantic"], FUSION_WEIGHTS["tfidf"], FUSION_WEIGHTS["freq"])
print(f"[固定权重] 语义 {W[0]} / TF-IDF {W[1]} / 词频 {W[2]}（系统实际配置）")
print(f"[样本] {len(sub)} 对，{len(docs)} 份文档分 5 折")

def ev(pairs, th):
    tp = fp = tn = fn = 0
    for r in pairs:
        s = W[0] * r["sem"] + W[1] * r["tfidf"] + W[2] * r["freq"]
        if s >= th:
            tp += r["y"] == 1; fp += r["y"] == 0
        else:
            fn += r["y"] == 1; tn += r["y"] == 0
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    n = len(pairs)
    return dict(acc=(tp + tn) / n if n else 0, p=P, r=R,
                f1=2 * P * R / (P + R) if P + R else 0, tp=tp, fp=fp, tn=tn, fn=fn, n=n)

print("\n" + "=" * 76)
print(f"{'折':<4}{'测试对':>7}{'阈值':>7}{'Acc':>9}{'P':>8}{'R':>8}{'F1':>8}")
accs, f1s, ps, rs = [], [], [], []
merged = dict(tp=0, fp=0, tn=0, fn=0)
folds = []
for k in range(5):
    tr = [r for r in sub if r["fold"] != k]
    te = [r for r in sub if r["fold"] == k]
    th = max(((ev(tr, i / 100)["f1"], i / 100) for i in range(20, 96)))[1]
    m = ev(te, th)
    folds.append(dict(fold=k, th=round(th, 2), n_test=len(te), **m))
    accs.append(m["acc"]); f1s.append(m["f1"]); ps.append(m["p"]); rs.append(m["r"])
    for key in ("tp", "fp", "tn", "fn"):
        merged[key] += m[key]
    print(f"{k+1:<4}{len(te):>7}{th:>7.2f}{m['acc']:>9.2%}{m['p']:>8.1%}{m['r']:>8.1%}{m['f1']:>8.1%}")

print("-" * 76)
print(f"{'均值':<4}{'':>7}{'':>7}{stx.mean(accs):>9.2%}{stx.mean(ps):>8.1%}{stx.mean(rs):>8.1%}{stx.mean(f1s):>8.1%}")
print(f"{'标准差':<3}{'':>7}{'':>7}{stx.pstdev(accs):>9.2%}{stx.pstdev(ps):>8.1%}{stx.pstdev(rs):>8.1%}{stx.pstdev(f1s):>8.1%}")

n = sum(merged.values())
P = merged["tp"] / (merged["tp"] + merged["fp"]) if merged["tp"] + merged["fp"] else 0
R = merged["tp"] / (merged["tp"] + merged["fn"]) if merged["tp"] + merged["fn"] else 0
print(f"\n[合并混淆矩阵] TP={merged['tp']} FP={merged['fp']} TN={merged['tn']} FN={merged['fn']}")
print(f"[合并指标] Acc {(merged['tp']+merged['tn'])/n:.2%}  P {P:.2%}  R {R:.2%}  "
      f"F1 {2*P*R/(P+R):.2%}  (n={n})")

json.dump(dict(weights=W, folds=folds,
               mean=dict(acc=round(stx.mean(accs), 4), p=round(stx.mean(ps), 4),
                         r=round(stx.mean(rs), 4), f1=round(stx.mean(f1s), 4)),
               std=dict(acc=round(stx.pstdev(accs), 4), p=round(stx.pstdev(ps), 4),
                        r=round(stx.pstdev(rs), 4), f1=round(stx.pstdev(f1s), 4)),
               merged=dict(**merged, n=n, acc=round((merged["tp"]+merged["tn"])/n, 4),
                           p=round(P, 4), r=round(R, 4), f1=round(2*P*R/(P+R), 4))),
          open(os.path.join(HERE, "cv5_fixed_result.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n[完成] cv5_fixed_result.json")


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

    fixed = _json.load(open(_os.path.join(_here, "cv5_fixed_result.json"), encoding="utf-8"))
    search = _json.load(open(_os.path.join(_here, "cv5_result.json"), encoding="utf-8"))
    rows = [[f"第 {f['fold']+1} 折", str(f["n_test"]), f"{f['th']:.2f}", f"{f['acc']:.2%}",
             f"{f['p']:.1%}", f"{f['r']:.1%}", f"{f['f1']:.1%}"] for f in fixed["folds"]]
    rows.append(["5 折合并", str(fixed["merged"]["n"]), "—", f"{fixed['merged']['acc']:.2%}",
                 f"{fixed['merged']['p']:.2%}", f"{fixed['merged']['r']:.2%}",
                 f"{fixed['merged']['f1']:.2%}"])
    folds = fixed["folds"]

    blocks = [
        标题("一、测试目的"),
        段落("若在同一批数据上既标定权重与阈值、又报告指标，属于「用考题定答案、再用同一套考题打分」，"
             "结果偏乐观。交叉验证将「标定」与「评测」分离：按文档划分 5 折，每折用其余 4 折的文档"
             "标定参数，仅在被留出的折上评测一次；同一份作业的多个对子始终位于同一折，避免泄漏。"),
        标题("二、评测设置"),
        段落("· 数据集：437 对确定样本，来自 29 份作业，按文档划分为 5 折"),
        段落(f"· 权重：固定为系统实际配置 {fixed['weights'][0]} / {fixed['weights'][1]} / "
             f"{fixed['weights'][2]}，仅等级阈值在训练折上标定"),
        标题("三、数据结果"),
        表格(["折", "测试对", "阈值", "Acc", "P", "R", "F1"], rows,
             widths=[2.6 * cm, 2.2 * cm, 1.8 * cm, 2.3 * cm, 2.2 * cm,
                     2.2 * cm, 2.2 * cm]),
        段落(f"各折均值：Acc {fixed['mean']['acc']:.2%}、F1 {fixed['mean']['f1']:.2%}；"
             f"标准差：Acc {fixed['std']['acc']:.2%}、F1 {fixed['std']['f1']:.2%}", ST_NOTE),
        图表(lambda ax: (
            ax.plot([f["fold"] + 1 for f in folds], [f["f1"] for f in folds], "o-",
                    color="#2e75b6", linewidth=1.8, markersize=7, label="固定权重"),
            ax.plot([f["fold"] + 1 for f in search["folds"]], [f["f1"] for f in search["folds"]],
                    "s--", color="#a5a5a5", linewidth=1.5, markersize=6, label="折内搜索权重"),
            ax.set_xticks([1, 2, 3, 4, 5]), ax.set_xlabel("折次", fontsize=9),
            ax.set_ylabel("F1", fontsize=9), ax.set_title("各折 F1 对比", fontsize=10),
            ax.legend(fontsize=8), ax.grid(alpha=0.3, linestyle="--"), ax.set_axisbelow(True),
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")))),
        标题("四、结论"),
        段落(f"固定权重的 5 折合并结果为 Acc <b>{fixed['merged']['acc']:.2%}</b>、"
             f"P <b>{fixed['merged']['p']:.2%}</b>、R {fixed['merged']['r']:.2%}、"
             f"F1 <b>{fixed['merged']['f1']:.2%}</b>，各折阈值稳定于 0.82–0.83。"),
        段落(f"对照实验显示，若允许逐折重新搜索权重，5 折中有 4 折选出 0.10/0.85/0.05，"
             f"但第 {search['folds'][3]['fold']+1} 折退化为纯词频方案，合并 F1 降至 "
             f"{search['merged']['f1']:.2%}，低于固定权重的 {fixed['merged']['f1']:.2%}。"
             "说明小样本下固定权重可抑制标定抖动，跨折泛化更稳定，这也是系统采用固定权重的原因。"),
        段落("各折波动主要来自正样本较少（39 个抄袭对均分 5 折，每折约 8 个），单折方差较大，"
             "故以 5 折合并结果为主指标。", ST_NOTE),
    ]
    生成报告(_here, "06_交叉验证测试报告.pdf", "交叉验证测试报告",
             "按文档分组的 5 折交叉验证", blocks)


_make_report()
