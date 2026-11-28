# -*- coding: utf-8 -*-
"""
V3.1 三卷积核对照实验绘图（独立脚本）

读取：
    experiments/v31_kernel_compare/logs/train_log_v31_exp_k2.json
    experiments/v31_kernel_compare/logs/train_log_v31_exp_k23.json
    experiments/v31_kernel_compare/logs/train_log_v31_exp_k234.json

输出：
    experiments/v31_kernel_compare/kernel_comparison_v31.png
    experiments/v31_kernel_compare/kernel_comparison_v31.json
    experiments/v31_kernel_compare/kernel_comparison_v31.csv

用法：
    python experiments/v31_kernel_compare/draw_comparison_v31.py
"""
# 论文产出：图 5-1 / 图 5-2 训练对比曲线绘制
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"
OUT_PNG = HERE / "kernel_comparison_v31.png"
OUT_JSON = HERE / "kernel_comparison_v31.json"
OUT_CSV = HERE / "kernel_comparison_v31.csv"

CONFIGS = [
    ("[2]", "exp_k2", "#409eff"),
    ("[2,3]", "exp_k23", "#67c23a"),
    ("[2,3,4]", "exp_k234", "#f56c6c"),
]

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def load(tag):
    p = LOG_DIR / f"train_log_v31_{tag}.json"
    if not p.exists():
        raise FileNotFoundError(f"缺少实验日志：{p}")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    if not d.get("epochs"):
        raise ValueError(f"日志没有逐轮结果：{p}")
    return d


def main():
    data = {}
    summary = []
    for label, tag, _ in CONFIGS:
        d = load(tag)
        cfg = d.get("config", {})
        actual = [int(x) for x in cfg.get("filter_sizes", [])]
        expected = [int(x) for x in label.strip("[]").split(",")]
        if actual != expected:
            raise ValueError(f"{tag} filter 不匹配：日志 {actual}，期望 {expected}")
        data[label] = d
        summary.append({
            "filter": label,
            "tag": tag,
            "best_acc": round(float(d["best_acc"]), 6),
            "best_epoch": int(d["best_epoch"]),
            "epochs_run": len(d["epochs"]),
            "seconds": float(d.get("seconds", 0)),
            "seed": cfg.get("seed"),
        })

    common = {
        "epochs": data["[2]"]["config"].get("epochs"),
        "lr": data["[2]"]["config"].get("lr"),
        "loss": data["[2]"]["config"].get("loss"),
        "seed": data["[2]"]["config"].get("seed"),
        "batch_size": data["[2]"]["config"].get("batch_size"),
        "vocab_size": data["[2]"]["config"].get("vocab_size"),
        "keep_single": data["[2]"]["config"].get("keep_single"),
        "use_avg_pool": data["[2]"]["config"].get("use_avg_pool"),
        "use_norm": data["[2]"]["config"].get("use_norm"),
        "stopwords": data["[2]"]["config"].get("stopwords"),
        "dataset": "LCQMC",
        "note": "三组同批、同数据、同预处理、同超参、同随机种子，仅卷积核不同；单次对照实验。",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.subplots_adjust(bottom=0.22)

    for label, tag, color in CONFIGS:
        d = data[label]
        eps = d["epochs"]
        xs = [e["epoch"] for e in eps]
        ys = [e["dev_acc"] for e in eps]
        ax1.plot(xs, ys, "-o", color=color, label=f"卷积核 {label}", markersize=4)
    ax1.set_title("V3.1 不同卷积核尺寸验证准确率对比", fontsize=13)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(1, int(common["epochs"] or 30) + 1, 2))

    labels = [x["filter"] for x in summary]
    values = [x["best_acc"] for x in summary]
    colors = [c for _, _, c in CONFIGS]
    bars = ax2.bar(labels, values, color=colors, width=0.55, edgecolor="white")
    for bar, item in zip(bars, summary):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            f"{item['best_acc']:.4f}\nep{item['best_epoch']}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )
    ax2.set_title("V3.1 不同卷积核尺寸最终验证准确率", fontsize=13)
    ax2.set_ylabel("Best Validation Accuracy")
    ax2.set_ylim(min(values) - 0.03, max(values) + 0.04)
    ax2.grid(True, alpha=0.3, axis="y")

    fig.text(
        0.5, 0.04,
        f"同批对照：30 轮 / lr {common['lr']} / MSE / no-norm / 词表 {common['vocab_size']} / seed {common['seed']}；"
        "仅卷积核不同；单次实验。线上生产权重 77.51% 为另一次同配置训练，未参与本图。",
        ha="center", fontsize=9, color="#555555",
    )

    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"common": common, "results": summary}, f, ensure_ascii=False, indent=2)

    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filter", "tag", "best_acc", "best_epoch", "epochs_run", "seconds", "seed"])
        w.writeheader()
        w.writerows(summary)

    print(f"[图] {OUT_PNG}")
    print(f"[JSON] {OUT_JSON}")
    print(f"[CSV] {OUT_CSV}")
    for s in summary:
        print(f"  {s['filter']:>8s}  best_acc={s['best_acc']:.4f}  best_epoch={s['best_epoch']}  seconds={s['seconds']:.0f}")


if __name__ == "__main__":
    main()
