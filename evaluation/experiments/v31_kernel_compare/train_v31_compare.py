# -*- coding: utf-8 -*-
"""
V3.1 三卷积核对照实验（独立实验脚本，不修改系统源码）

目的：
    在完全相同的数据、预处理、超参数和随机种子下，只改变卷积核尺寸，
    训练 [2] / [2,3] / [2,3,4] 三组模型，供论文第5章做同批对照实验。

重要边界：
    - 不导入、不修改 train_v31.py 的 main()；只复用它的数据读取、分词、
      词表构建、评估等纯函数。
    - 不写 model_save/active_model.json，不触发系统“择优上线”。
    - 词向量和词表使用 experiments 目录下的独立副本，不覆盖线上词表。
    - 模型、日志、曲线、归档全部写在 experiments/v31_kernel_compare 下。

用法：
    python experiments/v31_kernel_compare/train_v31_compare.py \
        --filter 2 --tag exp_k2 --epochs 30 --lr 0.001 --seed 42 --patience 30
"""
# 论文产出：卷积核 [2]/[2,3]/[2,3,4] 对照实验（表 5-5：74.96% / 76.88% / 77.53%）
import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
TRAIN_DIR = PROJECT_ROOT / "train"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAIN_DIR))

# 复用线上 V3.1 的预处理/词表/评估实现，避免实验和线上两套算法
import train_v31 as base  # noqa: E402
from check_system.textcnn_model_v3 import TextCNNv3  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "dataset"
MODEL_DIR = HERE / "models"
LOG_DIR = HERE / "logs"
RUN_DIR = HERE / "runs"
CACHE_DIR = HERE / "cache"
for d in (MODEL_DIR, LOG_DIR, RUN_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

BASE_W2V = PROJECT_ROOT / "model_save" / "w2v_v31_kA-F_mse.model"
W2V_PATH = CACHE_DIR / "w2v_v31_cmp_kA-F_mse.model"
VOCAB_PATH = CACHE_DIR / "vocab_v31_cmp_kA-F_mse.json"

DEVICE = base.DEVICE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_vocab_and_embedding(w2v):
    """读取已冻结的实验词表，并按同一份 Word2Vec 生成 embedding 矩阵。"""
    with open(VOCAB_PATH, encoding="utf-8") as f:
        w2i = json.load(f)
    emb = torch.zeros(len(w2i), base.EMBED_DIM)
    hit = 0
    for w, i in w2i.items():
        if w in w2v.wv:
            emb[i] = torch.tensor(w2v.wv[w])
            hit += 1
    print(f"[Vocab] 复用冻结词表 {VOCAB_PATH.name}：{len(w2i)} 词，Word2Vec 覆盖 {hit}/{len(w2i)}")
    return w2i, emb


def draw_curves(log, out_path: Path, tag: str):
    """单组实验的 Loss / Accuracy 曲线，便于逐组追溯。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    eps = log["epochs"]
    xs = [e["epoch"] for e in eps]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

    ax1.plot(xs, [e["loss"] for e in eps], "r-o", label="训练Loss")
    ax1.plot(xs, [e["dev_loss"] for e in eps], "b-o", label="验证Loss")
    ax1.set_title(f"V3.1 对照实验 Loss 曲线（{tag}）")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(xs, [e["train_acc"] for e in eps], "r-o", label="训练Acc")
    ax2.plot(xs, [e["dev_acc"] for e in eps], "b-o", label="验证Acc")
    ax2.set_title(f"V3.1 对照实验 准确率曲线（{tag}）")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def archive_run(run_name: str, log_path: Path, curve_path: Path, model_path: Path, config_text: str):
    d = RUN_DIR / run_name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(log_path, d / "训练日志.json")
    shutil.copy2(curve_path, d / "训练曲线.png")
    shutil.copy2(model_path, d / "模型权重.pth")
    with open(d / "训练配置.txt", "w", encoding="utf-8") as f:
        f.write(config_text)
    print(f"[归档] {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="2,3,4", help='卷积核尺寸，如 "2"、"2,3"、"2,3,4"')
    ap.add_argument("--tag", required=True, help="实验标签，如 exp_k2 / exp_k23 / exp_k234")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=30, help="连续多少轮无提升后早停；30 表示跑满 30 轮")
    args = ap.parse_args()

    FILTERS = base.parse_filters(args.filter)
    set_seed(args.seed)

    print("=" * 78)
    print(f"[对照实验] tag={args.tag}  filter={FILTERS}  epochs={args.epochs}  lr={args.lr}  seed={args.seed}")
    print(f"[环境] device={DEVICE}  torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    print("=" * 78)

    tr = base.read_lcqmc(str(DATA_DIR / "lcqmc_train.txt"))
    dv = base.read_lcqmc(str(DATA_DIR / "lcqmc_dev.txt"))
    print(f"[数据] train {len(tr)} / dev {len(dv)}")

    # 词向量缓存：第一次运行时从线上 V3.1 缓存复制，之后只读取副本
    if not W2V_PATH.exists():
        if not BASE_W2V.exists():
            raise FileNotFoundError(f"缺少 Word2Vec 缓存：{BASE_W2V}")
        shutil.copy2(BASE_W2V, W2V_PATH)
        print(f"[Word2Vec] 已复制线上缓存到 {W2V_PATH}")
    w2v = base.build_w2v(base.make_tokenizer(True, False), str(W2V_PATH))

    tok = base.make_tokenizer(keep_single=True, use_stop=False)
    if VOCAB_PATH.exists():
        w2i, emb = load_vocab_and_embedding(w2v)
    else:
        w2i, emb = base.build_vocab(tr + dv, tok, w2v, str(VOCAB_PATH))
        print(f"[Vocab] 已冻结实验词表 {VOCAB_PATH}")

    t0 = time.time()
    ds_tr = base.encode_all(tr, tok, w2i)
    ds_dv = base.encode_all(dv, tok, w2i)
    print(f"[缓存] 分词+转ID 完成 {time.time() - t0:.1f}s")

    # 固定 DataLoader 的 shuffle 顺序，保证三组同种子下数据顺序一致
    g = torch.Generator()
    g.manual_seed(args.seed)
    tr_ld = DataLoader(ds_tr, batch_size=base.BATCH_SIZE, shuffle=True, generator=g, num_workers=0, pin_memory=True)
    dv_ld = DataLoader(ds_dv, batch_size=base.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = TextCNNv3(
        len(w2i), base.EMBED_DIM, FILTERS, base.NUM_FILTERS, base.DROPOUT, emb,
        use_avg_pool=True, use_norm=False,
    ).to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    best, best_ep, wait = 0.0, 0, 0
    log = {
        "config": {
            "tag": args.tag,
            "filter_sizes": FILTERS,
            "epochs": args.epochs,
            "lr": args.lr,
            "loss": "mse",
            "seed": args.seed,
            "patience": args.patience,
            "keep_single": True,
            "use_avg_pool": True,
            "use_norm": False,
            "stopwords": False,
            "vocab_size": base.VOCAB_SIZE,
            "batch_size": base.BATCH_SIZE,
            "device": str(DEVICE),
        },
        "data": {"train": len(tr), "dev": len(dv)},
        "epochs": [],
    }
    model_path = MODEL_DIR / f"textcnn_v31_{args.tag}.pth"
    run_name = f"训练TextCNNv3.1模型_k{'-'.join(str(k) for k in FILTERS)}_{datetime.now():%Y%m%d_%H%M%S}"

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tl = corr = tot = 0
        for a, b, y in tr_ld:
            a, b, y = a.to(DEVICE), b.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            cos = F.cosine_similarity(model(a), model(b), dim=1)
            loss = F.mse_loss(cos, y)
            loss.backward()
            opt.step()
            tl += loss.item()
            corr += ((cos >= 0.5).float() == y).sum().item()
            tot += y.size(0)

        vacc, vloss = base.evaluate(model, dv_ld, "mse")
        sched.step(vacc)
        log["epochs"].append({
            "epoch": ep,
            "loss": round(tl / len(tr_ld), 4),
            "dev_loss": round(vloss, 4),
            "train_acc": round(corr / tot, 4),
            "dev_acc": round(vacc, 4),
        })

        mark = ""
        if vacc > best:
            best, best_ep, wait = vacc, ep, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab_size": len(w2i),
                "embed_dim": base.EMBED_DIM,
                "filter_sizes": FILTERS,
                "num_filters": base.NUM_FILTERS,
                "max_seq_len": base.MAX_SEQ_LEN,
                "best_acc": best,
                "best_epoch": best_ep,
                "tag": args.tag,
                "arch": "v3",
                "vocab_file": VOCAB_PATH.name,
                "config": log["config"],
            }, model_path)
            mark = " ← best"
        else:
            wait += 1

        print(f"  ep{ep:02d} loss {tl / len(tr_ld):.4f} train {corr / tot:.4f} dev {vacc:.4f}{mark} ({time.time() - t0:.0f}s)")
        if wait >= args.patience:
            print(f"[早停] 连续 {args.patience} 轮无提升，第 {ep} 轮停止")
            break

    log["best_acc"] = round(best, 4)
    log["best_epoch"] = best_ep
    log["seconds"] = round(time.time() - t0, 1)
    log["run_dir"] = run_name

    log_path = LOG_DIR / f"train_log_v31_{args.tag}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    curve_path = LOG_DIR / f"train_curve_v31_{args.tag}.png"
    draw_curves(log, curve_path, args.tag)

    config_text = (
        f"实验类型: V3.1 三卷积核同批对照\n"
        f"训练时间: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"卷积核: {FILTERS}\n轮数: {args.epochs}\n学习率: {args.lr}\n"
        f"损失: mse\nLN: 关\n双池化: 开\n单字: 保留\n停用词: 不过滤\n"
        f"随机种子: {args.seed}\n早停 patience: {args.patience}\n"
        f"best dev acc: {best:.4f} @ ep{best_ep}\n耗时: {log['seconds']}s\n"
        f"tag: {args.tag}\n"
        f"数据: LCQMC train={len(tr)} / dev={len(dv)}\n"
        f"词表: {VOCAB_PATH}\n"
        f"说明: 本实验不写 active_model.json，不影响线上模型。\n"
    )
    archive_run(run_name, log_path, curve_path, model_path, config_text)

    print(f"\n[完成] {args.tag} best dev acc = {best:.4f} @ ep{best_ep}，耗时 {log['seconds']}s")
    print(f"[输出] 模型 {model_path}")
    print(f"[输出] 日志 {log_path}")
    print(f"[输出] 曲线 {curve_path}")


if __name__ == "__main__":
    main()
