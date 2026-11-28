# -*- coding: utf-8 -*-
"""
训练脚本 v3.1：GPU + 预分词缓存 + 与线上系统完全一致的预处理。

相对 v3.0 的两处关键修正：
  ① 分词缓存：v3.0 每轮都重新对 47 万条文本做 jieba 分词，CPU 成为瓶颈、GPU 空转；
     现改为训练前一次性分好并转为张量，训练循环内不再分词。
  ② 预处理与线上对齐：v3.0 训练用「jieba 直切」，线上 check_system/text_preprocess.py
     用「clean_text → jieba → 停用词过滤」。训练与推理输入分布不一致会系统性拉低精度。
     现将训练侧预处理写成与 text_preprocess 逐字一致（保留单字词），保证训练/推理同分布。

用法同 v3.0：
  python train_v31.py --epochs 30 --tag full
  python train_v31.py --no-single --no-avgpool --no-norm --loss mse --tag a0   # 复现 v2
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       产物生命周期（30 天清理 / 巡检 / 按次归档）
#  二       数据与预处理（清洗 / 分词器 / LCQMC 读取）
#  三       词向量与词表构建（Word2Vec / word2id / 编码）
#  四       评估与曲线（dev 评估 / 参数解析 / 曲线绘制）
#  五       主流程 main()（训练循环 / 择优上线 / 日志落盘）
# ═════════════════════════════════════════════════════════════
import os, sys, json, time, argparse, re, shutil
from datetime import datetime
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import jieba
from gensim.models import Word2Vec
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data", "dataset")
SAVE_DIR = os.path.join(BASE_DIR, "model_save")
RUNS_DIR = os.path.join(BASE_DIR, "train", "train_runs")
# 归档保留天数：仅用于「巡检提示」，训练脚本本身不执行删除。
# train/train_runs/ 下的每次训练归档（训练日志 + 曲线 + 权重副本）是论文实验数据的一部分，
# 不能被训练脚本在后台自动清掉；实际清理由运维脚本手动执行：
#     python evaluation/experiments/09_运维维护/清理过期训练产物.py --apply   （默认仅预演，不删）
RUN_KEEP_DAYS = 30


# ── 一、产物生命周期 ────────────────────────────────────────────────────────
#    用途：用途：训练产物按次归档后保留 30 天，过期清理；inspect_old_runs 只巡检上报，archive_run 执行归档
#    包含：包含：cleanup_old_runs / inspect_old_runs / archive_run
def cleanup_old_runs(keep_days=RUN_KEEP_DAYS):
    """删除超过 keep_days 天的训练归档目录（按目录修改时间）。

    ⚠ 高危操作，仅供手动运维与自动化测试使用：
      - 训练流程**不会**自动调用本函数（训练结束只做 inspect_old_runs 巡检提示），
        避免论文实验数据被后台自动清掉；
      - 生产环境手动清理请用 evaluation/experiments/09_运维维护/清理过期训练产物.py（默认预演）。

    参数：
        keep_days (int): 保留天数

    返回：
        int: 已删除的目录数量
    """
    if not os.path.isdir(RUNS_DIR):
        return 0
    removed = 0
    cutoff = time.time() - keep_days * 86400
    for name in os.listdir(RUNS_DIR):
        p = os.path.join(RUNS_DIR, name)
        if os.path.isdir(p) and os.path.getmtime(p) < cutoff:
            try:
                shutil.rmtree(p)
                removed += 1
            except Exception as e:
                print(f"[保留策略] 删除失败 {name}: {e}")
    if removed:
        print(f"[保留策略] 已清理 {removed} 个超过 {keep_days} 天的训练目录")
    return removed


def inspect_old_runs(keep_days=RUN_KEEP_DAYS):
    """巡检超过 keep_days 天的训练归档目录：只统计并提示，绝不删除。

    训练流程在结束时调用本函数（而非 cleanup_old_runs），
    确保训练归档（论文实验数据）不会被自动删除。

    参数：
        keep_days (int): 保留天数阈值

    返回：
        int: 过期归档目录的数量
    """
    if not os.path.isdir(RUNS_DIR):
        return 0
    cutoff = time.time() - keep_days * 86400
    expired = []
    for name in sorted(os.listdir(RUNS_DIR)):
        p = os.path.join(RUNS_DIR, name)
        if os.path.isdir(p) and os.path.getmtime(p) < cutoff:
            expired.append(name)
    if expired:
        print(f"[归档巡检] 有 {len(expired)} 个训练归档超过 {keep_days} 天（属实验数据，默认保留）：")
        for n in expired:
            print(f"    - {n}")
        print("[归档巡检] 如确需清理请手动执行："
              "python evaluation/experiments/09_运维维护/清理过期训练产物.py --apply")
    else:
        print(f"[归档巡检] 无超过 {keep_days} 天的训练归档")
    return len(expired)


def archive_run(run_name, log_path, curve_path, model_path, config_text):
    """把本次训练的日志/曲线/权重复制到独立目录，便于按次追溯。"""
    d = os.path.join(RUNS_DIR, run_name)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(log_path):
        shutil.copy2(log_path, os.path.join(d, "训练日志.json"))
    if curve_path and os.path.exists(curve_path):
        shutil.copy2(curve_path, os.path.join(d, "训练曲线.png"))
    if model_path and os.path.exists(model_path):
        shutil.copy2(model_path, os.path.join(d, "模型权重.pth"))
    with open(os.path.join(d, "训练配置.txt"), "w", encoding="utf-8") as f:
        f.write(config_text)
    print(f"[归档] {d}")
    return d

VOCAB_SIZE = 30000
EMBED_DIM = 128
NUM_FILTERS = 64
DROPOUT = 0.3
MAX_SEQ_LEN = 32
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 停用词表：与 text_preprocess.py 同源
STOPWORDS = set()
_sp = os.path.join(BASE_DIR, "stopwords.txt")
if os.path.exists(_sp):
    with open(_sp, "r", encoding="utf-8") as f:
        STOPWORDS = {ln.strip() for ln in f if ln.strip()}


# ── 二、数据与预处理 ────────────────────────────────────────────────────────
#    用途：用途：文本清洗、jieba 分词器构建（可去单字词/加停用词）、LCQMC 数据集读取
#    包含：包含：clean_text / make_tokenizer / read_lcqmc
def clean_text(text):
    """与 text_preprocess.clean_text 逐字一致"""
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_tokenizer(keep_single, use_stop=False):
    """use_stop=False：不过滤停用词（语义分支应保留“不/没/会”等否定与能愿词）；
       use_stop=True ：过滤停用词（统计分支适用）。"""
    if keep_single:
        return lambda t: [w for w in jieba.lcut(clean_text(t)) if (not use_stop) or w not in STOPWORDS]
    return lambda t: [w for w in jieba.lcut(clean_text(t)) if len(w) > 1 and ((not use_stop) or w not in STOPWORDS)]


def read_lcqmc(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split("\t")
            if len(p) == 3:
                out.append((p[0], p[1], int(p[2])))
    return out


# ── 三、词向量与词表构建 ────────────────────────────────────────────────────────
#    用途：用途：Skip-gram 训练 Word2Vec 词向量、按词频构建词表与预训练嵌入矩阵、全量编码
#    包含：包含：build_w2v / build_vocab / encode_all
def build_w2v(tok, path):
    if os.path.exists(path):
        print(f"[Word2Vec] 加载缓存 {os.path.basename(path)}")
        return Word2Vec.load(path)
    print("[Word2Vec] 训练中...")
    sents = []
    for src in ("lcqmc_train.txt", "lcqmc_dev.txt"):
        for s1, s2, _ in read_lcqmc(os.path.join(DATA_DIR, src)):
            sents.append(tok(s1)); sents.append(tok(s2))
    m = Word2Vec(sentences=sents, vector_size=EMBED_DIM, window=5, min_count=2,
                 workers=4, epochs=10, sg=1)
    m.save(path)
    print(f"[Word2Vec] 完成，词表 {len(m.wv)}")
    return m


def build_vocab(pairs, tok, w2v, path):
    cnt = Counter()
    for s1, s2, _ in pairs:
        cnt.update(tok(s1)); cnt.update(tok(s2))
    w2i = {"<PAD>": 0, "<UNK>": 1}
    for w, _ in cnt.most_common(VOCAB_SIZE - 2):
        w2i[w] = len(w2i)
    emb = torch.zeros(len(w2i), EMBED_DIM)
    hit = 0
    for w, i in w2i.items():
        if w in w2v.wv:
            emb[i] = torch.tensor(w2v.wv[w])
            hit += 1
    json.dump(w2i, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[Vocab] {len(w2i)} 词，Word2Vec 覆盖 {hit}/{len(w2i)}")
    return w2i, emb


def encode_all(pairs, tok, w2i):
    """一次性分词并转 ID 张量（训练循环内不再分词）"""
    n = len(pairs)
    A = torch.zeros((n, MAX_SEQ_LEN), dtype=torch.long)
    B = torch.zeros((n, MAX_SEQ_LEN), dtype=torch.long)
    Y = torch.zeros(n)
    for i, (s1, s2, y) in enumerate(pairs):
        for j, s in enumerate((s1, s2)):
            ids = [w2i.get(w, 1) for w in tok(s)][:MAX_SEQ_LEN]
            (A if j == 0 else B)[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        Y[i] = float(y)
    return TensorDataset(A, B, Y)


# ── 四、评估与曲线 ────────────────────────────────────────────────────────
#    用途：用途：验证集评估（准确率/损失）、卷积核参数解析、训练曲线绘制
#    包含：包含：evaluate / parse_filters / draw_curves
def evaluate(model, loader, loss_kind="bce"):
    """返回 (验证集准确率, 验证集平均损失)。损失口径与训练一致。"""
    model.eval(); corr = tot = 0; total_loss = 0.0
    with torch.no_grad():
        for a, b, y in loader:
            y = y.to(DEVICE)
            cos = F.cosine_similarity(model(a.to(DEVICE)), model(b.to(DEVICE)), dim=1)
            loss = (F.binary_cross_entropy((cos + 1) / 2, y) if loss_kind == "bce"
                    else F.mse_loss(cos, y))
            total_loss += loss.item() * y.size(0)
            corr += ((cos >= 0.5).float() == y).sum().item()
            tot += y.size(0)
    return corr / tot, total_loss / max(tot, 1)


def parse_filters(text):
    """解析 --filter 参数，如 "2,3,4"；去重升序，限制在 1~5。"""
    vals = sorted({int(x) for x in str(text).split(",") if str(x).strip()})
    if not vals:
        raise ValueError("--filter 不能为空")
    if any(v < 1 or v > 5 for v in vals):
        raise ValueError(f"卷积核尺寸应在 1~5，当前 {vals}")
    return vals


def draw_curves(log, tag):
    """按训练日志绘制 Loss / Acc 曲线，供前端“训练曲线”展示。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    eps = log.get("epochs", [])
    xs = [e["epoch"] for e in eps]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    ax1.plot(xs, [e["loss"] for e in eps], "r-o", label="训练Loss")
    if any("dev_loss" in e for e in eps):
        ax1.plot(xs, [e.get("dev_loss", 0) for e in eps], "b-o", label="验证Loss")
    ax1.set_title(f"Loss变化曲线 (v3.1 / {tag})")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(xs, [e["train_acc"] for e in eps], "r-o", label="训练Acc")
    ax2.plot(xs, [e["dev_acc"] for e in eps], "b-o", label="验证Acc")
    ax2.set_title(f"准确率变化曲线 (v3.1 / {tag})")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    cdir = os.path.join(BASE_DIR, "train", "train_logs")
    os.makedirs(cdir, exist_ok=True)
    out = os.path.join(cdir, f"train_curve_v31_{tag}.png")
    plt.savefig(out, dpi=150)
    plt.savefig(os.path.join(cdir, "train_curve.png"), dpi=150)
    plt.close()
    print(f"[Curve] {out}")


# ── 五、主流程 ────────────────────────────────────────────────────────
#    用途：用途：训练主循环——数据准备、模型构建、逐轮训练评估、best 权重保存与日志落盘
#    包含：包含：main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-single", action="store_true")
    ap.add_argument("--no-avgpool", action="store_true")
    ap.add_argument("--no-norm", action="store_true")
    ap.add_argument("--loss", default="bce", choices=["bce", "mse"])
    ap.add_argument("--tag", default="full")
    ap.add_argument("--filter", default="2,3,4", help="卷积核尺寸，逗号分隔，如 2 或 2,3 或 2,3,4")
    ap.add_argument("--stop", action="store_true", help="过滤停用词（默认不过滤）")
    args = ap.parse_args()

    FILTERS = parse_filters(args.filter)
    keep_single, use_avg, use_norm = not args.no_single, not args.no_avgpool, not args.no_norm
    tok = make_tokenizer(keep_single, args.stop)
    sfx = ("k" if keep_single else "n") + ("A" if use_avg else "M") + ("N" if use_norm else "-") + ("S" if args.stop else "F") + f"_{args.loss}"
    print(f"[配置] {args.tag} | 单字={'保留' if keep_single else '丢弃'} 双池化={'开' if use_avg else '关'} "
          f"LN={'开' if use_norm else '关'} 停用词={'过滤' if args.stop else '保留'} 损失={args.loss} "
          f"卷积核={FILTERS} ep={args.epochs} bs={BATCH_SIZE} 设备={DEVICE}")

    tr = read_lcqmc(os.path.join(DATA_DIR, "lcqmc_train.txt"))
    dv = read_lcqmc(os.path.join(DATA_DIR, "lcqmc_dev.txt"))
    print(f"[数据] train {len(tr)} / dev {len(dv)}")

    w2v = build_w2v(tok, os.path.join(SAVE_DIR, f"w2v_v31_{sfx}.model"))
    w2i, emb = build_vocab(tr + dv, tok, w2v, os.path.join(SAVE_DIR, f"vocab_v31_{sfx}.json"))

    t0 = time.time()
    ds_tr = encode_all(tr, tok, w2i)
    ds_dv = encode_all(dv, tok, w2i)
    print(f"[缓存] 分词+转ID 完成 {time.time()-t0:.1f}s")

    from check_system.textcnn_model_v3 import TextCNNv3
    # 消融开关通过构造参数生效，与生产推理共用同一实现（不再替换 forward）
    model = TextCNNv3(len(w2i), EMBED_DIM, FILTERS, NUM_FILTERS, DROPOUT, emb,
                      use_avg_pool=use_avg, use_norm=use_norm).to(DEVICE)

    tr_ld = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    dv_ld = DataLoader(ds_dv, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    best, best_ep, wait = 0.0, 0, 0
    log = {"config": vars(args), "epochs": []}
    model_path = os.path.join(SAVE_DIR, f"textcnn_v31_{args.tag}.pth")
    run_name = f"训练TextCNNv3.1模型_k{'-'.join(str(k) for k in FILTERS)}_{datetime.now():%Y%m%d_%H%M%S}"
    log["run_dir"] = run_name
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = corr = tot = 0
        for a, b, y in tr_ld:
            a, b, y = a.to(DEVICE), b.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            cos = F.cosine_similarity(model(a), model(b), dim=1)
            loss = F.binary_cross_entropy((cos + 1) / 2, y) if args.loss == "bce" else F.mse_loss(cos, y)
            loss.backward(); opt.step()
            tl += loss.item(); corr += ((cos >= 0.5).float() == y).sum().item(); tot += y.size(0)
        vacc, vloss = evaluate(model, dv_ld, args.loss); sched.step(vacc)
        log["epochs"].append({"epoch": ep, "loss": round(tl / len(tr_ld), 4),
                              "dev_loss": round(vloss, 4),
                              "train_acc": round(corr / tot, 4), "dev_acc": round(vacc, 4)})
        mark = ""
        if vacc > best:
            best, best_ep, wait = vacc, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "vocab_size": len(w2i),
                        "embed_dim": EMBED_DIM, "filter_sizes": FILTERS, "num_filters": NUM_FILTERS,
                        "max_seq_len": MAX_SEQ_LEN, "best_acc": best, "tag": args.tag,
                        "suffix": sfx, "arch": "v3", "vocab_file": f"vocab_v31_{sfx}.json",
                        "config": vars(args)},
                       model_path)
            mark = " ← best"
        else:
            wait += 1
        print(f"  ep{ep:02d} loss {tl/len(tr_ld):.4f} train {corr/tot:.4f} dev {vacc:.4f}{mark} ({time.time()-t0:.0f}s)")
        if wait >= 8:
            print(f"[早停] 第 {ep} 轮停止"); break

    log["best_acc"], log["best_epoch"] = round(best, 4), best_ep
    log["seconds"] = round(time.time() - t0, 1)
    log_path = os.path.join(BASE_DIR, "train", f"train_log_v31_{args.tag}.json")
    json.dump(log, open(log_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    draw_curves(log, args.tag)
    config_text = (f"训练时间: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                   f"卷积核: {FILTERS}\n轮数: {args.epochs}\n学习率: {args.lr}\n"
                   f"损失: {args.loss}\nLN: {'开' if use_norm else '关'}\n"
                   f"双池化: {'开' if use_avg else '关'}\n单字: {'保留' if keep_single else '丢弃'}\n"
                   f"best dev acc: {best:.4f} @ ep{best_ep}\n耗时: {log['seconds']}s\n"
                   f"tag: {args.tag}\n")
    archive_run(run_name, log_path,
                os.path.join(BASE_DIR, "train", "train_logs", f"train_curve_v31_{args.tag}.png"),
                model_path, config_text)
    # 只巡检不删除：训练归档属论文实验数据，清理须由运维脚本手动执行
    inspect_old_runs()
    print(f"\n[完成] best dev acc = {best:.4f} @ ep{best_ep}，耗时 {time.time()-t0:.0f}s，tag={args.tag}")


if __name__ == "__main__":
    main()
