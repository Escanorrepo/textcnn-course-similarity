# -*- coding: utf-8 -*-
"""清理超过 30 天的训练归档目录（train/train_runs/训练TextCNNv3.1模型_*）。

默认预演，只统计；加 --apply 才真正删除。
训练脚本每次结束也会自动调用同样的清理逻辑，本脚本用于手动巡检。
"""
import os
import time
import shutil
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS_DIR = os.path.join(BASE_DIR, "train", "train_runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30, help="保留天数，默认 30")
    ap.add_argument("--apply", action="store_true", help="真正删除；不加则只预演")
    args = ap.parse_args()

    if not os.path.isdir(RUNS_DIR):
        print(f"[跳过] 目录不存在: {RUNS_DIR}")
        return 0
    cutoff = time.time() - args.days * 86400
    expired, alive = [], []
    for name in sorted(os.listdir(RUNS_DIR)):
        p = os.path.join(RUNS_DIR, name)
        if not os.path.isdir(p):
            continue
        mtime = os.path.getmtime(p)
        (expired if mtime < cutoff else alive).append((name, mtime))

    print(f"目录: {RUNS_DIR}")
    print(f"保留 {args.days} 天 | 未过期 {len(alive)} 个 | 过期 {len(expired)} 个")
    for name, mt in expired:
        print(f"  [过期] {name}  ({time.strftime('%Y-%m-%d %H:%M', time.localtime(mt))})")
    if not args.apply:
        print("预演结束；加 --apply 执行删除")
        return 0
    ok = fail = 0
    for name, _ in expired:
        try:
            shutil.rmtree(os.path.join(RUNS_DIR, name))
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  [失败] {name}: {e}")
    print(f"完成：删除 {ok} 个，失败 {fail} 个")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
