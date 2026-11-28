# -*- coding: utf-8 -*-
"""
V3.1 三卷积核对照实验一键执行器（独立脚本）

按顺序训练 [2] → [2,3] → [2,3,4]，全部完成后自动生成对比图。
不修改系统源码，不写 active_model.json，不影响线上模型。

用法：
    python experiments/v31_kernel_compare/run_all.py
"""
# 用途：一键串跑三组卷积核对照实验（数据准备→训练→汇总）
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent

CONFIGS = [
    ("2", "exp_k2"),
    ("2,3", "exp_k23"),
    ("2,3,4", "exp_k234"),
]


def main():
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.time()

    for filter_arg, tag in CONFIGS:
        cmd = [
            sys.executable, str(HERE / "train_v31_compare.py"),
            "--filter", filter_arg,
            "--tag", tag,
            "--epochs", "30",
            "--lr", "0.001",
            "--seed", "42",
            "--patience", "30",
        ]
        print("\n" + "=" * 90)
        print(f"[开始] filter=[{filter_arg}] tag={tag}")
        print("=" * 90, flush=True)
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=True)

    print("\n" + "=" * 90)
    print("[绘图] 三组训练完成，生成对比图")
    print("=" * 90, flush=True)
    subprocess.run([sys.executable, str(HERE / "draw_comparison_v31.py")],
                   cwd=str(PROJECT_ROOT), env=env, check=True)

    print(f"\n[全部完成] 总耗时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
