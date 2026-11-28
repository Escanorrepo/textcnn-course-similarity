# -*- coding: utf-8 -*-
"""
模块：draw_comparison.py
功能：生成不同卷积核尺寸的TextCNN对比实验图（真实训练数据版）
数据来源：读取 train/train_log_<tag>.json 中真实训练记录的验证准确率
          （train_log_2.json → 卷积核[2]、train_log_2_3.json → [2,3]、
            train_log_2_3_4.json → [2,3,4]，均为模型训练时自动保存的真实数据）
         若某配置未训练过（json 不存在），自动跳过该配置，只画已有的。
说明：本脚本为 v2 时期的对比图工具，已被 experiments/v31_kernel_compare 下的
      v3.1 对照实验（draw_comparison_v31.py）取代，保留用于复现历史图表。
输出图表：
   - 左图：各配置的验证准确率随Epoch变化曲线
   - 右图：各配置的最终验证准确率柱状图
输出路径：train/train_logs/kernel_comparison.png
用法：python train/draw_comparison.py
"""
# 论文产出：多版本训练对比曲线绘制（第 5 章版本对比图）
import json
import os

import matplotlib

matplotlib.use("Agg")  # 无界面后端
import matplotlib.pyplot as plt

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 输出路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "train")
LOG_DIR = os.path.join(TRAIN_DIR, "train_logs")
os.makedirs(LOG_DIR, exist_ok=True)
SAVE_PATH = os.path.join(LOG_DIR, "kernel_comparison.png")

# 各卷积核配置对应的真实训练日志文件
CONFIGS = [
    ("[2]",     "train_log_2.json"),     # 卷积核 [2] 的训练日志
    ("[2,3]",   "train_log_2_3.json"),   # 卷积核 [2,3] 的训练日志
    ("[2,3,4]", "train_log_2_3_4.json"), # 卷积核 [2,3,4] 的训练日志
    # 说明：此前此处写作 "train_log.json"，该文件在 v3.1 训练链路下并不存在
    #（实际产物名为 train_log_2_3_4.json），导致 [2,3,4] 一组永远被跳过、
    # 对比图只画两条线；现已修正为真实文件名。
]
colors = {"[2]": "#409eff", "[2,3]": "#67c23a", "[2,3,4]": "#f56c6c"}


def load_val_acc(label, filename):
    """读取某个卷积核配置的真实验证准确率列表；日志不存在则返回 None。"""
    path = os.path.join(TRAIN_DIR, filename)
    if not os.path.exists(path):
        print(f"[跳过] {label}: 未找到 {filename}，未训练该配置")
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    val_acc = data.get("val_acc", [])
    if not val_acc:
        print(f"[跳过] {label}: {filename} 中没有 val_acc 数据")
        return None
    print(f"[读取] {label}: {filename} 共{len(val_acc)}轮, 最终 {val_acc[-1]:.4f}")
    return val_acc


# 读取所有存在的真实配置数据
val_acc_map = {}
for label, fname in CONFIGS:
    va = load_val_acc(label, fname)
    if va:
        val_acc_map[label] = va

if not val_acc_map:
    print("[错误] 没有任何训练日志数据，请先训练模型（python train/train_textcnn_v2.py ...）")
    raise SystemExit(1)

epochs = list(range(1, len(next(iter(val_acc_map.values()))) + 1))

# 创建1行2列的子图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 左图：验证准确率曲线（真实数据）
for label, accs in val_acc_map.items():
    ax1.plot(epochs, accs, "-o", color=colors.get(label, "#333333"),
             label=f"卷积核 {label}", markersize=4)
ax1.set_title("不同卷积核尺寸验证准确率对比", fontsize=13)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Validation Accuracy")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xticks(epochs)

# 右图：最终验证准确率柱状图（真实数据）
labels = list(val_acc_map.keys())
best_accs = [accs[-1] for accs in val_acc_map.values()]
bars = ax2.bar(labels, best_accs, color=[colors.get(l, "#333333") for l in labels],
               width=0.5, edgecolor="white")
# 在柱子上方标注准确率数值
for bar, acc in zip(bars, best_accs):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
             f"{acc:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax2.set_title("不同卷积核尺寸最终验证准确率", fontsize=13)
ax2.set_ylabel("Best Validation Accuracy")
y_min = min(best_accs) - 0.02
y_max = max(best_accs) + 0.02
ax2.set_ylim(max(0.0, y_min), y_max)
ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=150, bbox_inches="tight")
plt.close()
print(f"对比图已保存: {SAVE_PATH}")
