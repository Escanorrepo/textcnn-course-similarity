# -*- coding: utf-8 -*-
"""
阶段1：导出融合器训练数据（三路分数 + 标签 + 长度）。

用途：
    为「可学习融合器」准备训练数据。冻结 TextCNN，只复用它的 extract_feature
    计算语义分数；TF-IDF 与词频余弦复用 check_system.similarity 的现成函数。
    两个 regime 都采样：LCQMC 短文本 + 域内 437 对长文档，解决"只有一种长度
    导致自适应学不出来"的问题。

数据源：
    - LCQMC：data/dataset/lcqmc_test.txt（12,500 对，短文本，中位 12 字）
    - 域内：evaluation/experiments/00_评测数据/domain_corpus.json + label_v2_G_云计算.json
      （465 对标注，取抄袭39+独立398=437 二分类，排除灰区28）

输出：
    evaluation/experiments/04_优化实验/fusion_train.csv
    列：source, text_a, text_b, label, semantic, tfidf, freq, avg_len

约束：
    - 不改任何系统代码，不重训 TextCNN
    - 三路分数计算口径与 detect.py 第 102-138 行逐字一致
"""
import os
import sys
import csv
import json
import random

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
sys.path.insert(0, "D:/TxtCNN")
import django
django.setup()

from collections import Counter
from check_system.similarity import calc_cosine_similarity, calc_tfidf_similarity
from check_system.views.common import extract_feature
from check_system.text_preprocess import seg_text, filter_stopwords

BASE = "D:/TxtCNN"
OUT = BASE + "/evaluation/experiments/04_优化实验/fusion_train.csv"
LCQMC_TEST = BASE + "/data/dataset/lcqmc_test.txt"
CORPUS = BASE + "/evaluation/experiments/00_评测数据/domain_corpus.json"
LABELS = BASE + "/evaluation/experiments/00_评测数据/label_v2_G_云计算.json"

# LCQMC 抽样数量（长短平衡：短文本取 4000 对，域内 437 对全取）
LCQMC_SAMPLE = 4000
random.seed(42)


def three_scores(text_a, text_b):
    """与 detect.py 逐字一致的三路分数计算。"""
    fa = extract_feature(text_a)
    fb = extract_feature(text_b)
    sem = calc_cosine_similarity(fa.tolist(), fb.tolist()) if fa is not None and fb is not None else 0.0

    words_a = filter_stopwords(seg_text(text_a))
    words_b = filter_stopwords(seg_text(text_b))
    cnt_a = Counter(words_a)
    cnt_b = Counter(words_b)
    allw = set(cnt_a) | set(cnt_b)
    freq = calc_cosine_similarity([cnt_a.get(w, 0) for w in allw],
                                  [cnt_b.get(w, 0) for w in allw]) if allw else 0.0
    tfidf = calc_tfidf_similarity(words_a, words_b) if words_a and words_b else 0.0
    avg_len = (len(text_a) + len(text_b)) / 2.0
    return sem, tfidf, freq, avg_len


rows = []

# ── 1. LCQMC 短文本 ──
lcqmc = []
with open(LCQMC_TEST, encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) == 3:
            lcqmc.append((p[0], p[1], int(p[2])))
# 分层抽样：正负各半
pos = [x for x in lcqmc if x[2] == 1]
neg = [x for x in lcqmc if x[2] == 0]
random.shuffle(pos); random.shuffle(neg)
sample = pos[:LCQMC_SAMPLE // 2] + neg[:LCQMC_SAMPLE // 2]
print(f"[LCQMC] 抽样 {len(sample)} 对（正 {LCQMC_SAMPLE//2} / 负 {LCQMC_SAMPLE//2}）")
for i, (a, b, y) in enumerate(sample):
    sem, tfidf, freq, avg_len = three_scores(a, b)
    rows.append({
        "source": "lcqmc", "text_a": a[:40], "text_b": b[:40], "label": y,
        "semantic": round(sem, 6), "tfidf": round(tfidf, 6),
        "freq": round(freq, 6), "avg_len": round(avg_len, 2),
    })
    if (i + 1) % 500 == 0:
        print(f"  LCQMC {i+1}/{len(sample)}")

# ── 2. 域内长文档 ──
corpus = json.load(open(CORPUS, encoding="utf-8"))
labels = json.load(open(LABELS, encoding="utf-8"))
texts = {item["file"]: item["text"] for item in corpus["G_云计算"]}
n_domain = 0
for r in labels["rows"]:
    tier = r["tier"]
    if tier == "灰区":
        continue
    a, b = r["a"], r["b"]
    if a not in texts or b not in texts:
        continue
    sem, tfidf, freq, avg_len = three_scores(texts[a], texts[b])
    rows.append({
        "source": "domain", "text_a": a, "text_b": b, "label": 1 if tier == "抄袭" else 0,
        "semantic": round(sem, 6), "tfidf": round(tfidf, 6),
        "freq": round(freq, 6), "avg_len": round(avg_len, 2),
    })
    n_domain += 1
print(f"[域内] {n_domain} 对")

fields = ["source", "text_a", "text_b", "label", "semantic", "tfidf", "freq", "avg_len"]
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

from collections import Counter as C
print(f"\n导出完成: {OUT}")
print(f"总行数 {len(rows)}：LCQMC {C(r['source'] for r in rows)['lcqmc']} / 域内 {C(r['source'] for r in rows)['domain']}")
print(f"正例 {sum(r['label'] for r in rows)} / 负例 {len(rows)-sum(r['label'] for r in rows)}")
for src in ("lcqmc", "domain"):
    sub = [r["avg_len"] for r in rows if r["source"] == src]
    print(f"  {src} 平均长度: {sum(sub)/len(sub):.1f} 字")
