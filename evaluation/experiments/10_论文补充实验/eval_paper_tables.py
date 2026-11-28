# -*- coding: utf-8 -*-
"""论文第 5 章补充实验：LCQMC 测试集、域内测试集、消融、显著性。

只读现有模型与现有标注集，不修改线上代码和权重。
输出：同目录 paper_eval.json
"""
# 论文产出：论文数据表复算脚本（表 5-8 / 5-9 等数字复核工具）
import os, sys, json, time
import numpy as np
import torch
from collections import Counter

BASE = r"D:\TxtCNN"
sys.path.insert(0, BASE)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()

from check_system.views import common
from check_system.views.detect import pick_fusion_weights
from check_system.text_preprocess import seg_text, filter_stopwords
from check_system.similarity import calc_cosine_similarity, calc_tfidf_similarity
from scipy.stats import chi2, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "00_评测数据")
LCQMC_TEST = os.path.join(BASE, "data", "dataset", "lcqmc_test.txt")
WEIGHTS = {"semantic": 0.45, "tfidf": 0.40, "freq": 0.15}
TH = 0.5

common.model = None
common.load_model()
print(f"[模型] {common.model_config}")
print(f"[设备] {common.device}")


def read_pairs(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) == 3:
                out.append((p[0], p[1], int(p[2])))
    return out


def sem_vec(text):
    if not text.strip():
        return None
    return common.extract_feature(text)


def stat_tokens(text):
    w = filter_stopwords(seg_text(text))
    return w, Counter(w)


def pair_scores(texts, pairs):
    sem_cache, stat_cache = {}, {}
    t0 = time.time()
    uniq = list(dict.fromkeys([x for p in pairs for x in p[:2]]))
    for i, t in enumerate(uniq, 1):
        sem_cache[t] = sem_vec(t)
        stat_cache[t] = stat_tokens(t)
        if i % 1000 == 0:
            print(f"  [特征] {i}/{len(uniq)}  {time.time()-t0:.1f}s")
    rows = []
    for a, b, y in pairs:
        va, vb = sem_cache.get(a), sem_cache.get(b)
        s = 0.0
        if va is not None and vb is not None:
            na, nb = np.linalg.norm(va), np.linalg.norm(vb)
            s = float(np.dot(va, vb) / (na * nb + 1e-12))
        wa, ca = stat_cache[a]
        wb, cb = stat_cache[b]
        aw = set(ca) | set(cb)
        fq = calc_cosine_similarity([ca.get(x, 0) for x in aw], [cb.get(x, 0) for x in aw]) if aw else 0.0
        tf = calc_tfidf_similarity(wa, wb) if wa and wb else 0.0
        rows.append({"y": y, "sem": s, "tfidf": tf, "freq": fq,
                     "avg_len": (len(a) + len(b)) / 2})
    return rows


def met(scores, y, th):
    tp = int(sum(1 for s, yy in zip(scores, y) if s >= th and yy == 1))
    fp = int(sum(1 for s, yy in zip(scores, y) if s >= th and yy == 0))
    tn = int(sum(1 for s, yy in zip(scores, y) if s < th and yy == 0))
    fn = int(sum(1 for s, yy in zip(scores, y) if s < th and yy == 1))
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return dict(th=round(th, 2), acc=(tp + tn) / len(y), p=P, r=R, f1=F,
                tp=tp, fp=fp, tn=tn, fn=fn)


def best_met(scores, y):
    best = None
    for i in range(20, 96):
        m = met(scores, y, i / 100)
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best


def weighted(rows, w):
    a, b, c = w
    return [a * r["sem"] + b * r["tfidf"] + c * r["freq"] for r in rows]


def mcnemar(y, scores_a, th_a, scores_b, th_b):
    b = c = 0
    for yy, sa, sb in zip(y, scores_a, scores_b):
        oa = (sa >= th_a) == (yy == 1)
        ob = (sb >= th_b) == (yy == 1)
        if oa and not ob:
            b += 1
        elif not oa and ob:
            c += 1
    if b + c == 0:
        return dict(b=b, c=c, stat=0.0, p=1.0, method="无差异样本")
    if b + c < 25:
        p = float(binomtest(b, b + c, 0.5).pvalue)
        return dict(b=b, c=c, stat=None, p=round(p, 4), method="精确二项检验")
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return dict(b=b, c=c, stat=round(stat, 3), p=round(float(chi2.sf(stat, 1)), 4),
                method="卡方(连续性校正)")


def boot_ci(y, sa, sb, th_a, th_b, n=1000):
    ca = np.array([int((s >= th_a) == (yy == 1)) for s, yy in zip(sa, y)], dtype=np.int8)
    cb = np.array([int((s >= th_b) == (yy == 1)) for s, yy in zip(sb, y)], dtype=np.int8)
    diff = ca - cb
    rng = np.random.default_rng(42)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(diff), len(diff))
        vals.append(float(diff[idx].mean()))
    vals.sort()
    return [round(vals[int(n * 0.025)], 4), round(vals[int(n * 0.975)], 4)]


# ---------- LCQMC 测试集 ----------
pairs = read_pairs(LCQMC_TEST)
print(f"[LCQMC] {len(pairs)} 对")
rows = pair_scores(None, pairs)
y = [r["y"] for r in rows]
items = {"词频余弦": [r["freq"] for r in rows],
         "TF-IDF": [r["tfidf"] for r in rows],
         "TextCNN语义": [r["sem"] for r in rows]}
adaptive = []
for r in rows:
    w = pick_fusion_weights(r["avg_len"])
    adaptive.append(w["semantic"] * r["sem"] + w["tfidf"] * r["tfidf"] + w["freq"] * r["freq"])
items["三算法融合"] = adaptive
configs = items
lcqmc_methods = {k: met(v, y, TH) for k, v in configs.items()}
# LCQMC 短文本场景按自适应权重（0.85/0.10/0.05）做组件消融，仅作诊断
lcqmc_abl = {
    "完整融合 (0.85/0.10/0.05)": adaptive,
    "仅TextCNN (1/0/0)": weighted(rows, (1, 0, 0)),
    "仅统计 (0/0.667/0.333)": weighted(rows, (0, 0.10 / 0.15, 0.05 / 0.15)),
    "TextCNN+TF-IDF (0.895/0.105/0)": weighted(rows, (0.85 / 0.95, 0.10 / 0.95, 0)),
}
lcqmc_abl = {k: met(v, y, TH) for k, v in lcqmc_abl.items()}
# 以 TextCNN 为基线，融合为对照
lcqmc_mcn = mcnemar(y, configs["三算法融合"], TH, configs["TextCNN语义"], TH)
lcqmc_ci = boot_ci(y, configs["三算法融合"], configs["TextCNN语义"], TH, TH)
lcqmc = dict(n=len(y), npos=sum(y), threshold=TH, methods=lcqmc_methods,
             ablation=lcqmc_abl, mcnemar_fusion_vs_textcnn=lcqmc_mcn,
             ci_acc_diff_fusion_minus_textcnn=lcqmc_ci)
print("[LCQMC]", json.dumps(lcqmc, ensure_ascii=False, indent=1))

# ---------- 域内测试集 ----------
lab = json.load(open(os.path.join(DATA_DIR, "label_v2_G_云计算.json"), encoding="utf-8"))
sub = [r for r in lab["rows"] if r["ratio"] >= 0.25 or r["ratio"] < 0.10]
for r in sub:
    r["y"] = 1 if r["ratio"] >= 0.25 else 0
clean = lab["clean"]
sem_cache, stat_cache = {}, {}
for f, t in clean.items():
    sem_cache[f] = sem_vec(t)
    stat_cache[f] = stat_tokens(t)
for r in sub:
    a, b = r["a"], r["b"]
    va, vb = sem_cache.get(a), sem_cache.get(b)
    r["sem"] = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)) if va is not None and vb is not None else 0.0
    wa, ca = stat_cache[a]
    wb, cb = stat_cache[b]
    aw = set(ca) | set(cb)
    r["freq"] = calc_cosine_similarity([ca.get(x, 0) for x in aw], [cb.get(x, 0) for x in aw]) if aw else 0.0
    r["tfidf"] = calc_tfidf_similarity(wa, wb) if wa and wb else 0.0
    r["mix"] = 0.45 * r["sem"] + 0.40 * r["tfidf"] + 0.15 * r["freq"]
domain_methods = {}
for key, name in [("sem", "TextCNN语义"), ("tfidf", "TF-IDF"), ("freq", "词频余弦"), ("mix", "三算法融合")]:
    domain_methods[name] = best_met([r[key] for r in sub], [r["y"] for r in sub])
domain_abl = {
    "完整融合 (0.45/0.40/0.15)": best_met([r["mix"] for r in sub], [r["y"] for r in sub]),
    "仅TextCNN (1/0/0)": best_met([r["sem"] for r in sub], [r["y"] for r in sub]),
    "仅统计 (0/0.727/0.273)": best_met([0.40 / 0.55 * r["tfidf"] + 0.15 / 0.55 * r["freq"] for r in sub], [r["y"] for r in sub]),
    "TextCNN+TF-IDF (0.529/0.471/0)": best_met([0.45 / 0.85 * r["sem"] + 0.40 / 0.85 * r["tfidf"] for r in sub], [r["y"] for r in sub]),
}
domain_mcn = {}
for key, name in [("sem", "仅语义"), ("tfidf", "仅 TF-IDF"), ("freq", "仅词频")]:
    th_a = domain_methods["三算法融合"]["th"]
    th_b = domain_methods[{"仅语义": "TextCNN语义", "仅 TF-IDF": "TF-IDF", "仅词频": "词频余弦"}[name]]["th"]
    domain_mcn[name] = mcnemar([r["y"] for r in sub], [r["mix"] for r in sub], th_a,
                               [r[key] for r in sub], th_b)
# SBERT 外部基线，读取已有同源结果
b = json.load(open(os.path.join(os.path.dirname(HERE), "07_外部基线", "baseline_result.json"), encoding="utf-8"))
domain = dict(n=len(sub), npos=sum(r["y"] for r in sub), methods=domain_methods,
              ablation=domain_abl, mcnemar=domain_mcn,
              sbert=dict(n=b["n"], npos=b["npos"], metrics=b["best"],
                         auc=b["auc"], latency_ms=b["latency_ms"], model=b["model"]))
print("[域内]", json.dumps(domain, ensure_ascii=False, indent=1))

out = dict(weights=WEIGHTS, lcqmc=lcqmc, domain=domain,
           source=dict(lcqmc=LCQMC_TEST, domain=os.path.join(DATA_DIR, "label_v2_G_云计算.json"),
                       sbert=os.path.join(os.path.dirname(HERE), "07_外部基线", "baseline_result.json")))
json.dump(out, open(os.path.join(HERE, "paper_eval.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n[完成] paper_eval.json")
