# -*- coding: utf-8 -*-
"""用线上 v3.1 训练日志（train_log_v31_best.json）重绘训练曲线，供“查看训练曲线”展示。

说明：v3.1 日志未记录验证集 Loss，故 Loss 面板只画训练 Loss；准确率面板画训练/验证两条。
输出：train/train_logs/train_curve_v31.png 与 train/train_logs/train_curve.png
（后者是前端读取的默认文件；原 v2 曲线仍保留在 train_curve_2_3_4.png）
"""
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LOG_DIR = os.path.join(BASE_DIR, "train", "train_logs")
SRC = os.path.join(BASE_DIR, "train", "train_log_v31_best.json")

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

with open(SRC, "r", encoding="utf-8") as f:
    d = json.load(f)
eps = d.get("epochs", [])
xs = [e["epoch"] for e in eps]
train_loss = [e["loss"] for e in eps]
train_acc = [e["train_acc"] for e in eps]
dev_acc = [e["dev_acc"] for e in eps]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
ax1.plot(xs, train_loss, "r-o", label="训练Loss")
ax1.set_title("Loss变化曲线（线上 v3.1 / 30 轮；日志未记录验证Loss）")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.annotate(f"best dev acc={d.get('best_acc'):.4f} @ ep{d.get('best_epoch')}",
             xy=(0.02, 0.05), xycoords="axes fraction", fontsize=9, color="#666")

ax2.plot(xs, train_acc, "r-o", label="训练Acc")
ax2.plot(xs, dev_acc, "b-o", label="验证Acc")
ax2.set_title("准确率变化曲线（卷积核:[2,3,4]）")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
out1 = os.path.join(LOG_DIR, "train_curve_v31.png")
out2 = os.path.join(LOG_DIR, "train_curve.png")
plt.savefig(out1, dpi=150)
plt.savefig(out2, dpi=150)
plt.close()
print(f"[Curve] 已生成: {out1}")
print(f"[Curve] 已覆盖前端默认: {out2}")
print(f"[Data] 30 轮真实值，best dev acc={d.get('best_acc')} @ ep{d.get('best_epoch')}")
