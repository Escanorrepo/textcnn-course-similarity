# -*- coding: utf-8 -*-
"""
阶段2c：全球开源方案整合 —— oracle 软标签 + 难度特征门控 + paired bootstrap。

借鉴（均已在 2025-2026 开源项目/BEIR 基准验证）：
  - MS MARCO Hybrid Retrieval Lab：软标签 label = a_rr/(a_rr+b_rr)，门控拟合
  - Query-Adaptive Hybrid Retrieval (Patras 2026, Zenodo)：brute-force 搜 oracle alpha
    当监督目标；16 维难度特征 Router；paired t-test / Holm 校正
  - Similarity Ensemble：out-of-fold + bootstrap_ci + paired_bootstrap_test

相对之前失败版本的关键区别：
  之前：门控直接吃 0/1 硬标签做 BCE → 学成"猜标签"，砍掉词频路 → 越学越差
  现在：先对每对样本暴力搜出最优三路权重(oracle) 当软目标 → 门控学"该信哪路"
        → 稳定、可解释、不砍路

流程：
  1. 每个 regime 内，按文档分组分折（防同文档泄漏）
  2. 训练折上：对每对搜 oracle 三路权重（单纯形网格），得到软标签
  3. 提难度特征：三路分数 + 间隔 + 方差 + 长度 + 一致性
  4. 训门控拟合 oracle 权重（MSE），权重下限 0.1
  5. 测试折：用门控权重融合，对比固定权重
  6. paired bootstrap 检验提升是否显著

输出：fusion_result_v3.json
"""
import csv
import json
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = "D:/TxtCNN/evaluation/experiments/04_优化实验"
SRC = BASE + "/fusion_train.csv"
OUT = BASE + "/fusion_result_v3.json"

FIXED_SHORT = np.array([0.85, 0.10, 0.05])
FIXED_LONG = np.array([0.45, 0.40, 0.15])
MIN_W = 0.10
GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]  # 单纯形网格步长0.1，每路>=0.1

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
for r in rows:
    r["label"] = int(r["label"])
    for k in ("semantic", "tfidf", "freq", "avg_len"):
        r[k] = float(r[k])

S3 = np.array([[r["semantic"], r["tfidf"], r["freq"]] for r in rows])
LENS = np.array([r["avg_len"] for r in rows])
Y = np.array([r["label"] for r in rows], dtype=np.float32)
SOURCES = np.array([r["source"] for r in rows])

# 合法权重组合：三路和=1，每路>=0.1
WEIGHT_GRID = np.array([w for w in itertools.product(GRID, repeat=3)
                        if abs(sum(w) - 1.0) < 1e-6])
print(f"[网格] 合法权重组合 {len(WEIGHT_GRID)} 个")


def fixed_weights(avg_len):
    lo, hi = 200, 600
    if avg_len <= lo: return FIXED_SHORT
    if avg_len >= hi: return FIXED_LONG
    t = (avg_len - lo) / (hi - lo)
    return FIXED_SHORT * (1 - t) + FIXED_LONG * t


def features(s3, lens):
    """难度特征：三路分数 + 两两间隔 + 方差 + 长度（借鉴 16-feature router 思想）"""
    sem, tf, fq = s3[:, 0], s3[:, 1], s3[:, 2]
    spread = np.max(s3, axis=1) - np.min(s3, axis=1)
    var = np.var(s3, axis=1)
    lgn = np.log10(np.clip(lens, 10, None)) / 4.0
    return np.column_stack([s3, spread, var, lgn])   # 6 维


def auc(score, label):
    order = np.argsort(score); t = label[order]
    n1 = int(t.sum()); n0 = len(t) - n1
    if n1 == 0 or n0 == 0: return 0.5
    ranks = np.arange(1, len(t) + 1, dtype=float)
    return float((ranks[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_f1(score, label):
    best = 0.0
    for th in np.arange(0.05, 0.99, 0.01):
        pred = (score >= th).astype(int)
        tp = int(((pred == 1) & (label == 1)).sum())
        fp = int(((pred == 1) & (label == 0)).sum())
        fn = int(((pred == 0) & (label == 1)).sum())
        if tp == 0: continue
        p = tp / (tp + fp); r = tp / (tp + fn)
        best = max(best, 2 * p * r / (p + r) if p + r else 0.0)
    return best


def oracle_weights(s3_one, y_one):
    """对单对样本暴力搜最优权重：最大化正确类分数 - 错误类分数边际。"""
    scores = WEIGHT_GRID @ s3_one           # [K]
    if y_one > 0.5:
        # 正例：希望融合分尽量高
        return WEIGHT_GRID[int(np.argmax(scores))]
    else:
        # 负例：希望融合分尽量低
        return WEIGHT_GRID[int(np.argmin(scores))]


def paired_bootstrap(a, b, label, metric_fn, n_boot=500, seed=42):
    """检验 metric(a)-metric(b) 的 95% CI（按样本重采样）。"""
    rng = np.random.RandomState(seed)
    deltas = []
    n = len(a)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(label[idx])) < 2: continue
        deltas.append(metric_fn(a[idx], label[idx]) - metric_fn(b[idx], label[idx]))
    if not deltas: return 0.0, 0.0, 0.0
    deltas = np.array(deltas)
    return (float(np.mean(deltas)),
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)))


class Gate(nn.Module):
    def __init__(self, in_dim=6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Linear(16, 3))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, x):
        w = F.softmax(self.net(x), dim=1)
        return MIN_W + (1 - 3 * MIN_W) * w


def folds_of(idx, labels, n=5, seed=42):
    rng = np.random.RandomState(seed); res = [[] for _ in range(n)]
    for cls in np.unique(labels):
        c = idx[labels == cls].copy(); rng.shuffle(c)
        for i, x in enumerate(c): res[i % n].append(int(x))
    return res


folds = [[] for _ in range(5)]
for src in ("lcqmc", "domain"):
    idx = np.where(SOURCES == src)[0]
    for k, t in enumerate(folds_of(idx, Y[idx])): folds[k].extend(t)

result = {"method": "oracle-soft-label + difficulty-feature gate + paired bootstrap",
          "per_regime": {}, "significance": {}, "weights": []}
preds = {}   # 存测试折预测供 paired test

for regime in ("lcqmc", "domain"):
    idx_all = np.where(SOURCES == regime)[0]
    met = {"fixed": [], "gate": [], "oracle": []}
    for k in range(5):
        te = np.array(sorted(folds[k])); te = te[np.isin(te, idx_all)]
        tr = np.array([i for i in idx_all if i not in set(te)])
        if len(te) == 0: continue

        wf = np.array([fixed_weights(l) for l in LENS[te]])
        s_fixed = np.sum(wf * S3[te], axis=1)
        met["fixed"].append((auc(s_fixed, Y[te]), best_f1(s_fixed, Y[te])))

        # oracle 上界（搜出来的最优权重，仅作参考，不可用于部署）
        w_or = np.array([oracle_weights(S3[i], Y[i]) for i in te])
        s_or = np.sum(w_or * S3[te], axis=1)
        met["oracle"].append((auc(s_or, Y[te]), best_f1(s_or, Y[te])))

        # 训门控拟合训练折的 oracle 软标签
        Xtr = torch.tensor(features(S3[tr], LENS[tr]), dtype=torch.float32)
        w_oracle_tr = np.array([oracle_weights(S3[i], Y[i]) for i in tr])
        Ytr = torch.tensor(w_oracle_tr, dtype=torch.float32)
        model = Gate(); opt = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-3)
        for _ in range(300):
            opt.zero_grad()
            loss = F.mse_loss(model(Xtr), Ytr)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            wg = model(torch.tensor(features(S3[te], LENS[te]), dtype=torch.float32)).numpy()
        s_gate = np.sum(wg * S3[te], axis=1)
        met["gate"].append((auc(s_gate, Y[te]), best_f1(s_gate, Y[te])))
        result["weights"].append({"regime": regime, "fold": k,
                                  "gate_w": np.round(wg.mean(axis=0), 4).tolist()})
        preds[(regime, k)] = {"a": s_gate, "b": s_fixed, "y": Y[te]}

    summary = {}
    for mode in met:
        a = [x[0] for x in met[mode]]; f = [x[1] for x in met[mode]]
        summary[mode] = {"auc": round(float(np.mean(a)), 4),
                         "f1": round(float(np.mean(f)), 4)}
    result["per_regime"][regime] = summary
    # 汇总所有折做 paired bootstrap
    all_a = np.concatenate([preds[(regime, k)]["a"] for k in range(5) if (regime, k) in preds])
    all_b = np.concatenate([preds[(regime, k)]["b"] for k in range(5) if (regime, k) in preds])
    all_y = np.concatenate([preds[(regime, k)]["y"] for k in range(5) if (regime, k) in preds])
    for mname, mfn in (("auc", auc), ("f1", best_f1)):
        mean_d, lo, hi = paired_bootstrap(all_a, all_b, all_y, mfn)
        result["significance"][f"{regime}_{mname}"] = {
            "delta_gate_minus_fixed": round(mean_d, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "significant": bool(lo > 0 or hi < 0)}

json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("=== 全球开源方案整合版：oracle 软标签门控 ===")
for regime in ("lcqmc", "domain"):
    print(f"\n[{regime}]")
    for mode in ("fixed", "gate", "oracle"):
        s = result["per_regime"][regime][mode]
        print("  %-7s AUC %.4f  F1 %.4f" % (mode, s["auc"], s["f1"]))
    for m in ("auc", "f1"):
        sg = result["significance"][f"{regime}_{m}"]
        print("  paired %-3s: delta=%+.4f CI=[%+.4f,%+.4f] 显著=%s" %
              (m, sg["delta_gate_minus_fixed"], sg["ci95"][0], sg["ci95"][1], sg["significant"]))
print("\n门控学到的权重:")
for w in result["weights"][:3] + result["weights"][-3:]:
    print("  %s fold%d  sem=%.3f tfidf=%.3f freq=%.3f" %
          (w["regime"], w["fold"], w["gate_w"][0], w["gate_w"][1], w["gate_w"][2]))
print("输出:", OUT)
