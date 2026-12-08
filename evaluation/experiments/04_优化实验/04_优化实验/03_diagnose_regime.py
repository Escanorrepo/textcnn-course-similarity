# -*- coding: utf-8 -*-
"""
诊断脚本：分 regime 验证"学习融合"能否赢固定权重。

关键修正：之前把 LCQMC(短) 和域内(长) 混在一起算 AUC，两个分布完全不同的
数据集揉一块，评估本身失真。本脚本分 regime 单独评估。

对比三种：
  fixed    —— 论文人工权重（按长度插值）
  logistic —— 逻辑回归学全局权重（三路分数 -> 相似度）
  segment  —— 学分段权重：门控按长度分档，短/长各一组学到的权重（可解释）

输出：diagnose_regime.json
"""
import csv
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = "D:/TxtCNN/evaluation/experiments/04_优化实验"
SRC = BASE + "/fusion_train.csv"
OUT = BASE + "/diagnose_regime.json"

FIXED_SHORT = np.array([0.85, 0.10, 0.05])
FIXED_LONG = np.array([0.45, 0.40, 0.15])

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
for r in rows:
    r["label"] = int(r["label"])
    for k in ("semantic", "tfidf", "freq", "avg_len"):
        r[k] = float(r[k])

S3 = np.array([[r["semantic"], r["tfidf"], r["freq"]] for r in rows])
LENS = np.array([r["avg_len"] for r in rows])
Y = np.array([r["label"] for r in rows], dtype=np.float32)
SOURCES = np.array([r["source"] for r in rows])


def fixed_weights(avg_len):
    lo, hi = 200, 600
    if avg_len <= lo:
        return FIXED_SHORT
    if avg_len >= hi:
        return FIXED_LONG
    t = (avg_len - lo) / (hi - lo)
    return FIXED_SHORT * (1 - t) + FIXED_LONG * t


def auc(score, label):
    order = np.argsort(score)
    t = label[order]
    n1 = int(t.sum()); n0 = len(t) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = np.arange(1, len(t) + 1, dtype=float)
    return float((ranks[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_f1(score, label):
    best = 0.0
    for th in np.arange(0.05, 0.99, 0.01):
        pred = (score >= th).astype(int)
        tp = int(((pred == 1) & (label == 1)).sum())
        fp = int(((pred == 1) & (label == 0)).sum())
        fn = int(((pred == 0) & (label == 1)).sum())
        if tp == 0:
            continue
        p = tp / (tp + fp); r = tp / (tp + fn)
        best = max(best, 2 * p * r / (p + r) if p + r else 0.0)
    return best


def folds_of(idx, labels, n=5, seed=42):
    rng = np.random.RandomState(seed)
    res = [[] for _ in range(n)]
    for cls in np.unique(labels):
        c = idx[labels == cls].copy()
        rng.shuffle(c)
        for i, x in enumerate(c):
            res[i % n].append(int(x))
    return res


# 每个 regime 内部分折
folds = [[] for _ in range(5)]
for src in ("lcqmc", "domain"):
    idx = np.where(SOURCES == src)[0]
    for k, t in enumerate(folds_of(idx, Y[idx])):
        folds[k].extend(t)


def train_logistic(idx_tr, epochs=500, lr=0.05, wd=1e-3):
    """学一组全局权重 w（softmax），score = w·s3。"""
    w = nn.Parameter(torch.zeros(3))
    opt = torch.optim.Adam([w], lr=lr, weight_decay=wd)
    x = torch.tensor(S3[idx_tr], dtype=torch.float32)
    y = torch.tensor(Y[idx_tr], dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        ww = F.softmax(w, dim=0)
        sc = torch.clamp(x @ ww, 1e-4, 1 - 1e-4)
        loss = F.binary_cross_entropy(sc, y)
        loss.backward()
        opt.step()
    return F.softmax(w, dim=0).detach().numpy()


def train_segment(idx_tr, epochs=600, lr=0.05, wd=1e-3):
    """学分段权重：门控按长度分档，短/长各一组权重。"""
    ws = nn.Parameter(torch.zeros(3))   # 短文本权重 logits
    wl = nn.Parameter(torch.zeros(3))   # 长文档权重 logits
    t = nn.Parameter(torch.tensor(np.log10(300.0)))  # 分档阈值(log10字数)
    opt = torch.optim.Adam([ws, wl, t], lr=lr, weight_decay=wd)
    x = torch.tensor(S3[idx_tr], dtype=torch.float32)
    y = torch.tensor(Y[idx_tr], dtype=torch.float32)
    lgt = torch.tensor(np.log10(np.clip(LENS[idx_tr], 10, None)), dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        gate = torch.sigmoid((lgt - t) * 8.0).unsqueeze(1)  # 0=短,1=长
        w = (1 - gate) * F.softmax(ws, dim=0) + gate * F.softmax(wl, dim=0)
        sc = torch.clamp(torch.sum(w * x, dim=1), 1e-4, 1 - 1e-4)
        loss = F.binary_cross_entropy(sc, y)
        loss.backward()
        opt.step()
    return (F.softmax(ws, dim=0).detach().numpy(),
            F.softmax(wl, dim=0).detach().numpy(),
            float(10 ** t.item()))


result = {"per_regime": {}, "per_fold": [], "learned_params": []}

for regime in ("lcqmc", "domain"):
    idx_all = np.where(SOURCES == regime)[0]
    metrics = {"fixed": [], "logistic": [], "segment": []}
    for k in range(5):
        te = np.array(sorted(folds[k]))
        # 只在本 regime 内评估
        te = te[np.isin(te, idx_all)]
        tr = np.array([i for i in idx_all if i not in set(te)])
        if len(te) == 0:
            continue

        # fixed
        wf = np.array([fixed_weights(l) for l in LENS[te]])
        sc_f = np.sum(wf * S3[te], axis=1)
        metrics["fixed"].append((auc(sc_f, Y[te]), best_f1(sc_f, Y[te])))

        # logistic
        wl = train_logistic(tr)
        sc_l = np.sum(wl * S3[te], axis=1)
        metrics["logistic"].append((auc(sc_l, Y[te]), best_f1(sc_l, Y[te])))

        # segment
        wshort, wlong, thr = train_segment(tr)
        gate = (LENS[te] >= thr).astype(float)
        ws = np.array([wshort if g < 0.5 else wlong for g in gate])
        sc_s = np.sum(ws * S3[te], axis=1)
        metrics["segment"].append((auc(sc_s, Y[te]), best_f1(sc_s, Y[te])))
        result["learned_params"].append({
            "regime": regime, "fold": k,
            "w_short": np.round(wshort, 4).tolist(),
            "w_long": np.round(wlong, 4).tolist(),
            "threshold_chars": round(thr, 1),
        })

    summary = {}
    for mode in metrics:
        a = [x[0] for x in metrics[mode]]
        f = [x[1] for x in metrics[mode]]
        summary[mode] = {
            "auc_mean": round(float(np.mean(a)), 4),
            "auc_std": round(float(np.std(a)), 4),
            "f1_mean": round(float(np.mean(f)), 4),
            "f1_std": round(float(np.std(f)), 4),
        }
    result["per_regime"][regime] = summary

json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("=== 分 regime 诊断：学习融合能否赢固定权重 ===")
for regime in ("lcqmc", "domain"):
    print(f"\n[{regime}]")
    for mode in ("fixed", "logistic", "segment"):
        s = result["per_regime"][regime][mode]
        print("  %-9s AUC %.4f±%.4f  F1 %.4f±%.4f" %
              (mode, s["auc_mean"], s["auc_std"], s["f1_mean"], s["f1_std"]))
print("\n学到的分段参数（前2折）:")
for p in result["learned_params"][:4]:
    print("  %s fold%d 短=%s 长=%s 阈值=%.0f字" %
          (p["regime"], p["fold"], p["w_short"], p["w_long"], p["threshold_chars"]))
print("输出:", OUT)
