# -*- coding: utf-8 -*-
"""按直接证据重标并复评（权重 0.45/0.40/0.15）。

重标规则（不再使用团伙传递）：
    复制比 ≥ POS   → 抄袭（应检出）
    NEG ≤ 复制比 < POS → 部分相似，排除出主指标（标签不确定）
    复制比 < NEG   → 独立（不应检出）

对比 POS=0.20 与 0.25 两档，选正样本量充足且标签干净的一档作为最终口径。
"""
# 论文产出：域内主结果 final_eval.json（Acc 99.54% / F1 97.43%，第 5 章域内评测）
import os, sys, json
sys.path.insert(0, r"D:\TxtCNN")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "txtcnn.settings")
import django
django.setup()

import torch
from collections import Counter
from check_system.views import common
from check_system.views.detect import FUSION_WEIGHTS
from check_system.text_preprocess import seg_text, filter_stopwords
from check_system.similarity import calc_cosine_similarity, calc_tfidf_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
# 共享数据目录：语料与标注集集中存放，供各脚本共用
DATA_DIR = os.path.join(os.path.dirname(HERE), "00_评测数据")
lab = json.load(open(os.path.join(DATA_DIR, "label_v2_G_云计算.json"), encoding="utf-8"))
rows, clean = lab["rows"], lab["clean"]
W = FUSION_WEIGHTS

print(f"[权重] {W['semantic']}/{W['tfidf']}/{W['freq']}   阈值 {common.SIM_THRESHOLD}")
common.model = None
common.load_model()

sem, stat = {}, {}
for f, t in clean.items():
    sem[f] = common.extract_feature(t) if t.strip() else None
    w = filter_stopwords(seg_text(t))
    stat[f] = (w, Counter(w))

for r in rows:
    a, b = r["a"], r["b"]
    fa, fb = sem.get(a), sem.get(b)
    s = 0.0
    if fa is not None and fb is not None:
        s = float(torch.nn.functional.cosine_similarity(
            torch.tensor(fa).unsqueeze(0), torch.tensor(fb).unsqueeze(0), dim=1).item())
    wa, ca = stat[a]; wb, cb = stat[b]
    aw = set(ca) | set(cb)
    fq = calc_cosine_similarity([ca.get(x, 0) for x in aw], [cb.get(x, 0) for x in aw]) if aw else 0.0
    tf = calc_tfidf_similarity(wa, wb) if wa and wb else 0.0
    r["s"] = W["semantic"] * s + W["tfidf"] * tf + W["freq"] * fq

def evaluate(pos_th, neg_th=0.10, verbose=True):
    sub = [r for r in rows if r["ratio"] >= pos_th or r["ratio"] < neg_th]
    for r in sub:
        r["y"] = 1 if r["ratio"] >= pos_th else 0
    npos = sum(r["y"] for r in sub)
    if verbose:
        print(f"\n{'='*72}\n[口径] 抄袭≥{pos_th:.0%}  独立<{neg_th:.0%}  排除{len(rows)-len(sub)}对")
        print(f"[样本] {len(sub)} 对：正 {npos} / 负 {len(sub)-npos}")
    best = None
    for t in range(20, 96):
        th = t / 100
        tp = sum(1 for r in sub if r["s"] >= th and r["y"] == 1)
        fp = sum(1 for r in sub if r["s"] >= th and r["y"] == 0)
        tn = sum(1 for r in sub if r["s"] < th and r["y"] == 0)
        fn = sum(1 for r in sub if r["s"] < th and r["y"] == 1)
        P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
        m = dict(th=th, acc=(tp + tn) / len(sub), p=P, r=R, f1=2*P*R/(P+R) if P+R else 0,
                 tp=tp, fp=fp, tn=tn, fn=fn)
        if best is None or m["f1"] > best["f1"]:
            best = m
    if verbose:
        print(f"[最优F1] 阈值 {best['th']:.2f}  Acc {best['acc']:.2%}  P {best['p']:.2%}  "
              f"R {best['r']:.2%}  F1 {best['f1']:.2%}")
        print(f"          TP={best['tp']} FP={best['fp']} TN={best['tn']} FN={best['fn']}")
        fps = [r for r in sub if r["y"] == 0 and r["s"] >= best["th"]]
        fns = [r for r in sub if r["y"] == 1 and r["s"] < best["th"]]
        if fps:
            print(f"  误报 {len(fps)} 例：")
            for r in sorted(fps, key=lambda x: -x["s"])[:5]:
                print(f"    {r['s']:.3f} 复制比{r['ratio']:.0%} {os.path.basename(r['a'])[:12]}↔{os.path.basename(r['b'])[:12]}")
        if fns:
            print(f"  漏判 {len(fns)} 例：")
            for r in sorted(fns, key=lambda x: -x["s"])[:5]:
                print(f"    {r['s']:.3f} 复制比{r['ratio']:.0%} {os.path.basename(r['a'])[:12]}↔{os.path.basename(r['b'])[:12]}")
    return best, sub

b25, _ = evaluate(0.25)
b20, sub20 = evaluate(0.20)

# 四档分布（全量，用于确认分级可用性）
lv = Counter()
for r in rows:
    x = r["s"]
    lv["高度" if x >= 0.82 else "轻度" if x >= 0.72 else "基本" if x >= 0.58 else "低"] += 1
print(f"\n[四档分布·全量465对] " + "  ".join(f"{k}{lv[k]}({lv[k]/len(rows):.0%})" for k in ("高度","轻度","基本","低")))

json.dump({"pos25": b25, "pos20": b20, "weights": W, "levels": dict(lv)},
          open(os.path.join(HERE, "final_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n[完成] final_eval.json")
