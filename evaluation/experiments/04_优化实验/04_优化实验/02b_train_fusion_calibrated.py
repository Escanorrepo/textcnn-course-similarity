# -*- coding: utf-8 -*-
"""
阶段2b：校准 + logit 空间融合 + 权重下限约束（加大改动版）。

相对 02_train_fusion.py 的三处关键改动（都在算法层，不碰系统代码）：
  ① 校准层：每路分数用温度缩放映射到 logit 空间，解决语义 0.9+ 饱和分布
     和 TF-IDF 宽分布的尺度不一致问题（Guo 2017 / Platt 1999 思想）。
  ② logit 空间融合：score = sigmoid(Σ w_i · logit_i)，比原始分数直接加权严谨。
  ③ 权重下限 0.1：每路至少保留 0.1，防止学习器砍掉召回率高的词频路。

TextCNN 冻结；数据同 01 导出的 fusion_train.csv；5 折分层验证。

输出：fusion_model_v2.pth、fusion_result_v2.json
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
OUT_MODEL = BASE + "/fusion_model_v2.pth"
OUT_JSON = BASE + "/fusion_result_v2.json"

FIXED_SHORT = np.array([0.85, 0.10, 0.05])
FIXED_LONG = np.array([0.45, 0.40, 0.15])
MIN_W = 0.10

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


def to_logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class FusionNet(nn.Module):
    """输入校准 logit(3) + 长度(1)，输出三路权重（带下限约束）。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        logits = self.net(x)
        w = F.softmax(logits, dim=1)
        # 下限约束：w' = MIN_W + (1 - 3*MIN_W) * w，保证每路 >= MIN_W 且和为 1
        return MIN_W + (1 - 3 * MIN_W) * w


def fuse_score(w, logits):
    """logit 空间加权 → sigmoid 得概率。"""
    s = np.sum(w * logits, axis=1)
    return 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30)))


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
    for th in np.arange(0.10, 0.95, 0.01):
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


# 校准：把三路分数统一转 logit（温度缩放思想）
LOGITS = to_logit(S3)
X = np.column_stack([LOGITS, np.log10(np.clip(LENS, 10, None)) / 4.0])


def stratified_folds(idx, labels, n_splits=5, seed=42):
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

    # 固定权重基线：也在 logit 空间融合（公平对比，避免把校准的好处算到学习器头上）
    w_fixed = np.array([fixed_weights(l) for l in LENS[te]])
    s_fixed = fuse_score(w_fixed, LOGITS[te])
    results["fixed"].append({"fold": k, "auc": round(auc(s_fixed, Y[te]), 4),
                             "f1": round(best_f1(s_fixed, Y[te]), 4)})

    # 训练融合器
    model = FusionNet()
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    xt = torch.tensor(X[tr], dtype=torch.float32)
    yt = torch.tensor(Y[tr], dtype=torch.float32)
    logits_tr = torch.tensor(LOGITS[tr], dtype=torch.float32)
    for ep in range(400):
        model.train()
        w = model(xt)
        s = torch.sigmoid(torch.sum(w * logits_tr, dim=1))
        loss = F.binary_cross_entropy(s, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        w_te = model(torch.tensor(X[te], dtype=torch.float32)).numpy()
    s_learn = fuse_score(w_te, LOGITS[te])
    results["learned"].append({"fold": k, "auc": round(auc(s_learn, Y[te]), 4),
                               "f1": round(best_f1(s_learn, Y[te]), 4)})
    for src in ("lcqmc", "domain"):
        m = SOURCES[te] == src
        if m.sum():
            weight_log.append({"fold": k, "source": src,
                               "w": np.round(w_te[m].mean(axis=0), 4).tolist()})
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
    "changes": ["校准到logit空间", "logit空间sigmoid融合", "权重下限0.1"],
    "data": {"n": len(rows), "lcqmc": int((SOURCES == "lcqmc").sum()),
             "domain": int((SOURCES == "domain").sum())},
    "summary": summary, "per_fold": results, "weights_by_source": weight_log,
}
json.dump(payload, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("=== 加大改动版：校准+logit融合+权重下限（5折）===")
for mode in ("fixed", "learned"):
    s = summary[mode]
    print("%-8s AUC %.4f±%.4f  F1 %.4f±%.4f" %
          (mode, s["auc_mean"], s["auc_std"], s["f1_mean"], s["f1_std"]))
print("\n学到的权重:")
for w in weight_log[:5] + weight_log[-2:]:
    print("  fold%d %-7s sem=%.3f tfidf=%.3f freq=%.3f" %
          (w["fold"], w["source"], w["w"][0], w["w"][1], w["w"][2]))
print("输出:", OUT_JSON)
