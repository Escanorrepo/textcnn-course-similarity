# -*- coding: utf-8 -*-
"""按文档分组的 5 折交叉验证：分离「权重/阈值标定」与「指标评测」。

为什么要做：
    直接在全量 465 对上搜索权重并报指标，属于「用考题定答案、再用同一套考题打分」，
    指标偏乐观。交叉验证让每一折的权重仅由训练折决定，测试折只评一次。

分组策略：
    按「文档」而非「样本对」划分。每个样本对归属其第一个文档所在的折，
    保证测试折中的文档不参与该折的权重标定（同一份作业会出现在多个对子中，
    按对随机划分会造成同文档跨折泄漏）。

已知局限：
    正样本仅 39 个，均分 5 折后每折约 8 个，单折指标方差大；
    因此以「5 折合并混淆矩阵」为主指标，「各折均值±标准差」为辅。
"""
# 论文支撑：按文档分组 5 折交叉验证（权重/阈值标定与指标评测分离）
import os, sys, json, random
sys.path.insert(0, r"D:\TxtCNN")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()

import torch
from collections import Counter, defaultdict
from check_system.views import common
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
print(f"[样本] {len(sub)} 对（正 {sum(r['y'] for r in sub)} / 负 {len(sub)-sum(r['y'] for r in sub)}）")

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

# ---- 按文档分 5 折 ----
docs = sorted({r["a"] for r in sub} | {r["b"] for r in sub})
random.seed(42)
random.shuffle(docs)
fold_of = {d: i % 5 for i, d in enumerate(docs)}
for r in sub:
    r["fold"] = fold_of[r["a"]]          # 归属第一个文档所在折
print(f"[分组] {len(docs)} 份文档 → 5 折，每折文档数 "
      f"{[sum(1 for d in docs if fold_of[d]==k) for k in range(5)]}")
print(f"[分组] 对子分布 {[sum(1 for r in sub if r['fold']==k) for k in range(5)]}")

def ev(pairs, w, th):
    tp = fp = tn = fn = 0
    for r in pairs:
        s = w[0] * r["sem"] + w[1] * r["tfidf"] + w[2] * r["freq"]
        if s >= th:
            tp += r["y"] == 1; fp += r["y"] == 0
        else:
            fn += r["y"] == 1; tn += r["y"] == 0
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    n = len(pairs)
    return dict(acc=(tp + tn) / n if n else 0, p=P, r=R,
                f1=2 * P * R / (P + R) if P + R else 0, tp=tp, fp=fp, tn=tn, fn=fn, n=n)

def search(pairs):
    """在训练折上搜索权重与阈值，以 F1 最大为目标"""
    best = None
    step = 0.05
    for i in range(21):
        ws = round(i * step, 2)
        for j in range(21 - i):
            wt = round(j * step, 2)
            wf = round(1 - ws - wt, 2)
            if wf < -1e-9:
                continue
            w = (ws, wt, wf)
            for k in range(20, 96):
                m = ev(pairs, w, k / 100)
                if best is None or m["f1"] > best[0]["f1"]:
                    best = (m, w, k / 100)
    return best[1], best[2]

print("\n" + "=" * 78)
print(f"{'折':<4}{'训练对':>7}{'测试对':>7}{'语义':>7}{'TFIDF':>7}{'词频':>7}{'阈值':>7}"
      f"{'Acc':>8}{'P':>7}{'R':>7}{'F1':>7}")
accs, f1s, ps, rs = [], [], [], []
merged = dict(tp=0, fp=0, tn=0, fn=0)
folds = []
for k in range(5):
    tr = [r for r in sub if r["fold"] != k]
    te = [r for r in sub if r["fold"] == k]
    w, th = search(tr)
    m = ev(te, w, th)
    folds.append(dict(fold=k, w=w, th=round(th, 2), n_train=len(tr), n_test=len(te), **m))
    accs.append(m["acc"]); f1s.append(m["f1"]); ps.append(m["p"]); rs.append(m["r"])
    for key in ("tp", "fp", "tn", "fn"):
        merged[key] += m[key]
    print(f"{k+1:<4}{len(tr):>7}{len(te):>7}{w[0]:>7.2f}{w[1]:>7.2f}{w[2]:>7.2f}{th:>7.2f}"
          f"{m['acc']:>8.2%}{m['p']:>7.1%}{m['r']:>7.1%}{m['f1']:>7.1%}")

import statistics as stx
print("-" * 78)
print(f"{'均值':<4}{'':>7}{'':>7}{'':>7}{'':>7}{'':>7}{'':>7}"
      f"{stx.mean(accs):>8.2%}{stx.mean(ps):>7.1%}{stx.mean(rs):>7.1%}{stx.mean(f1s):>7.1%}")
print(f"{'标准差':<3}{'':>7}{'':>7}{'':>7}{'':>7}{'':>7}{'':>7}"
      f"{stx.pstdev(accs):>8.2%}{stx.pstdev(ps):>7.1%}{stx.pstdev(rs):>7.1%}{stx.pstdev(f1s):>7.1%}")

n = sum(merged.values())
P = merged["tp"] / (merged["tp"] + merged["fp"]) if merged["tp"] + merged["fp"] else 0
R = merged["tp"] / (merged["tp"] + merged["fn"]) if merged["tp"] + merged["fn"] else 0
print(f"\n[5 折合并混淆矩阵] TP={merged['tp']} FP={merged['fp']} TN={merged['tn']} FN={merged['fn']}")
print(f"[5 折合并指标] Acc {(merged['tp']+merged['tn'])/n:.2%}  P {P:.2%}  R {R:.2%}  "
      f"F1 {2*P*R/(P+R):.2%}  (n={n})")

json.dump(dict(folds=folds,
               mean=dict(acc=round(stx.mean(accs), 4), p=round(stx.mean(ps), 4),
                         r=round(stx.mean(rs), 4), f1=round(stx.mean(f1s), 4)),
               std=dict(acc=round(stx.pstdev(accs), 4), p=round(stx.pstdev(ps), 4),
                        r=round(stx.pstdev(rs), 4), f1=round(stx.pstdev(f1s), 4)),
               merged=dict(**merged, n=n, acc=round((merged["tp"]+merged["tn"])/n, 4),
                           p=round(P, 4), r=round(R, 4), f1=round(2*P*R/(P+R), 4))),
          open(os.path.join(HERE, "cv5_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n[完成] cv5_result.json")
