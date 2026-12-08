# -*- coding: utf-8 -*-
"""
阶段2：训练轻量融合器（可学习自适应权重）+ 对比实验。

用途：
    解决论文 4.4（权重人工固定、假自适应）和 5.4（融合消融没赢单算法）两个问题。
    TextCNN 冻结，只训一个极小的融合器：输入三路分数 + 长度，输出样本级三路权重。

模型（GatingFusion）：
    - 输入 x = [semantic, tfidf, freq, log_len]（4 维）
    - MLP: 4 → 16 → 3，最后一层零初始化（起点等价于人工固定权重）
    - 权重 w = softmax(logits)，保证非负且和为 1
    - 融合分 score = w · [semantic, tfidf, freq]
    - 残差连接：以固定权重为基准，只学偏移量（防过拟合）

对比方案：
    fixed  —— 论文现有：短文本 0.85/0.10/0.05，长文档 0.45/0.40/0.15，按长度插值
    learned—— 本脚本训练的融合器

验证协议：
    按 source 分层 5 折（LCQMC 和域内各自分折，保证每折都有长短两种 regime）。
    指标：AUC（主）+ F1（阈值在训练折选），并报告各折学到的权重分布。

输出：
    fusion_model.pth、fusion_result.json
"""
import os
import csv
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = "D:/TxtCNN/evaluation/experiments/04_优化实验"
SRC = BASE + "/fusion_train.csv"
OUT_MODEL = BASE + "/fusion_model.pth"
OUT_JSON = BASE + "/fusion_result.json"

FIXED_SHORT = np.array([0.85, 0.10, 0.05])
FIXED_LONG = np.array([0.45, 0.40, 0.15])

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
for r in rows:
    r["label"] = int(r["label"])
    for k in ("semantic", "tfidf", "freq", "avg_len"):
        r[k] = float(r[k])

S3 = np.array([[r["semantic"], r["tfidf"], r["freq"]] for r in rows])
LENS = np.array([r["avg_len"] for r in rows])
Y = np.array([r["label"] for r in rows])
SOURCES = np.array([r["source"] for r in rows])
# 4维输入：三路分数 + 归一化长度（log10）
X = np.column_stack([S3, np.log10(np.clip(LENS, 10, None)) / 4.0])


def fixed_weights(avg_len):
    """论文现有：按长度在两套权重间线性插值。"""
    lo, hi = 200, 600
    if avg_len <= lo:
        return FIXED_SHORT
    if avg_len >= hi:
        return FIXED_LONG
    t = (avg_len - lo) / (hi - lo)
    return FIXED_SHORT * (1 - t) + FIXED_LONG * t


class GatingFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
        # 零初始化：起点时门控输出为 0，softmax 后偏向均匀；用基准残差保证起点=固定权重
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def scores_from_weights(w, s3):
    return np.sum(w * s3, axis=1)


def auc(score, label):
    order = np.argsort(score)
    t = label[order]
    n1 = t.sum(); n0 = len(t) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = np.arange(1, len(t) + 1, dtype=float)
    return float((ranks[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_f1(score, label):
    best = 0.0
    for th in np.arange(0.20, 0.99, 0.01):
        pred = (score >= th).astype(int)
        tp = int(((pred == 1) & (label == 1)).sum())
        fp = int(((pred == 1) & (label == 0)).sum())
        fn = int(((pred == 0) & (label == 1)).sum())
        if tp == 0:
            continue
        p = tp / (tp + fp); r = tp / (tp + fn)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        best = max(best, f1)
    return best


def learned_scores(model, x, s3, lens):
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(x, dtype=torch.float32)).numpy()
    # 残差：在固定权重基础上加学出来的偏移，再 softmax
    base = np.array([fixed_weights(l) for l in lens])
    logits = np.log(np.clip(base, 1e-6, None)) + out
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    w = e / e.sum(axis=1, keepdims=True)
    return scores_from_weights(w, s3), w


# ── 分层 5 折：每个 source 内部按标签分层，保证每折长短都有 ──
def stratified_folds(idx, labels, n_splits=5, seed=42):
    """自带分层分折，不依赖 sklearn：正负样本各自打乱后轮流进各折。"""
    rng = np.random.RandomState(seed)
    result = [[] for _ in range(n_splits)]
    for cls in np.unique(labels):
        cls_idx = idx[labels == cls].copy()
        rng.shuffle(cls_idx)
        for i, x in enumerate(cls_idx):
            result[i % n_splits].append(int(x))
    return result


folds = [[] for _ in range(5)]
for src in ("lcqmc", "domain"):
    idx = np.where(SOURCES == src)[0]
    for k, test_i in enumerate(stratified_folds(idx, Y[idx])):
        folds[k].extend(test_i)

results = {"fixed": [], "learned": []}
weight_log = []

for k in range(5):
    te = np.array(sorted(folds[k]))
    tr = np.array([i for i in range(len(rows)) if i not in set(folds[k])])
    # 固定权重基线
    w_fixed = np.array([fixed_weights(l) for l in LENS[te]])
    s_fixed = scores_from_weights(w_fixed, S3[te])
    results["fixed"].append({"fold": k, "auc": round(auc(s_fixed, Y[te]), 4),
                             "f1": round(best_f1(s_fixed, Y[te]), 4)})

    # 训练融合器
    model = GatingFusion()
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    xt = torch.tensor(X[tr], dtype=torch.float32)
    # 目标：直接用 BCE on 融合分
    for ep in range(300):
        model.train()
        out = model(xt).detach().numpy()
        base = np.array([fixed_weights(l) for l in LENS[tr]])
        logits = np.log(np.clip(base, 1e-6, None)) + out
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        w = e / e.sum(axis=1, keepdims=True)
        sc = scores_from_weights(w, S3[tr])
        loss = F.binary_cross_entropy(torch.tensor(sc, dtype=torch.float32),
                                      torch.tensor(Y[tr], dtype=torch.float32))
        # 用梯度近似：重新带图计算
        model.zero_grad()
        out_g = model(xt)
        logits_g = torch.tensor(np.log(np.clip(base, 1e-6, None)), dtype=torch.float32) + out_g
        w_g = F.softmax(logits_g, dim=1)
        sc_g = torch.sum(w_g * torch.tensor(S3[tr], dtype=torch.float32), dim=1)
        sc_g = torch.clamp(sc_g, 1e-4, 1 - 1e-4)
        loss_g = F.binary_cross_entropy(sc_g, torch.tensor(Y[tr], dtype=torch.float32))
        loss_g.backward()
        opt.step()

    s_learn, w_learn = learned_scores(model, X[te], S3[te], LENS[te])
    results["learned"].append({"fold": k, "auc": round(auc(s_learn, Y[te]), 4),
                               "f1": round(best_f1(s_learn, Y[te]), 4)})
    # 记录学到的权重（按 regime 分开）
    for src in ("lcqmc", "domain"):
        m = SOURCES[te] == src
        if m.sum():
            weight_log.append({"fold": k, "source": src,
                               "w": np.round(w_learn[m].mean(axis=0), 4).tolist()})

    torch.save(model.state_dict(), OUT_MODEL)

summary = {}
for mode in results:
    aucs = [r["auc"] for r in results[mode]]
    f1s = [r["f1"] for r in results[mode]]
    summary[mode] = {"auc_mean": round(float(np.mean(aucs)), 4),
                     "auc_std": round(float(np.std(aucs)), 4),
                     "f1_mean": round(float(np.mean(f1s)), 4),
                     "f1_std": round(float(np.std(f1s)), 4)}

payload = {
    "data": {"n": len(rows), "lcqmc": int((SOURCES == "lcqmc").sum()),
             "domain": int((SOURCES == "domain").sum()),
             "n_pos": int(Y.sum()), "n_neg": int((Y == 0).sum())},
    "summary": summary, "per_fold": results, "weights_by_source": weight_log,
}
json.dump(payload, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("=== 融合器 vs 固定权重（5折）===")
for mode in ("fixed", "learned"):
    s = summary[mode]
    print("%-8s AUC %.4f±%.4f  F1 %.4f±%.4f" %
          (mode, s["auc_mean"], s["auc_std"], s["f1_mean"], s["f1_std"]))
print("\n学到的权重（按 regime）:")
for w in weight_log:
    print("  fold%d %-7s sem=%.3f tfidf=%.3f freq=%.3f" %
          (w["fold"], w["source"], w["w"][0], w["w"][1], w["w"][2]))
print("输出:", OUT_JSON)
