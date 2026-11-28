# -*- coding: utf-8 -*-
"""
训练脚本 v3：针对 v2 实测诊断出的三处缺陷做改进，其余条件保持不变以便对比。

v2 实测问题（2026-11-26 诊断）：
  · 分词环节丢弃全部单字词，中文单字占 jieba 分词结果 39.33%，信息损失严重；
  · 仅用最大池化 + ReLU，输出恒非负，句向量余弦饱和（中位数 0.87、75% 分位 0.99）；
  · 以余弦值拟合 0/1 标签的 MSE 回归，分类判别力弱；训练仅 10 轮，验证准确率仍在上升。

v3 改动：
  ① tokenize 保留单字词，仅过滤纯标点与空白；
  ② 最大池化 + 平均池化双路拼接，输出端加 LayerNorm；
  ③ 损失改为二元交叉熵（余弦映射到 [0,1]）；
  ④ 训练 30 轮并引入早停。

用法：
  python train_v3.py                     # 全开（默认）
  python train_v3.py --no-single         # 关闭改动①（回到丢弃单字）
  python train_v3.py --no-avgpool        # 关闭改动②的平均池化
  python train_v3.py --no-norm           # 关闭改动②的 LayerNorm
  python train_v3.py --loss mse          # 关闭改动③（回到 MSE）
  python train_v3.py --epochs 30 --tag full

⚠ 状态：已废弃（deprecated）
  本脚本是 v3.0 的历史版本，已被 train_v31.py 取代，保留用于论文中的
  版本演进对照与消融复现，日常训练请使用 train_v31.py（线上模型与
  experiments/v31_kernel_compare 对照实验均由 v3.1 链路产出）。
  已知问题（本次已修）：产出的 checkpoint 未写 arch/vocab_file 字段，
  线上 load_model 会按 v2 架构构建网络导致权重形状不匹配而加载失败。
"""
# 论文支撑：v3 版本训练脚本（第 4 章模型迭代演进对照）
import os, sys, json, time, argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import jieba
from gensim.models import Word2Vec
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data", "dataset")
SAVE_DIR = os.path.join(BASE_DIR, "model_save")

VOCAB_SIZE = 30000
EMBED_DIM = 128
NUM_FILTERS = 64
DROPOUT = 0.3
MAX_SEQ_LEN = 32
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def punc_only(w):
    """判断是否为纯标点/空白片段"""
    return all((not ch.isalnum()) and (not '\u4e00' <= ch <= '\u9fff') for ch in w)


def read_lcqmc(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split("\t")
            if len(p) == 3:
                pairs.append((p[0], p[1], int(p[2])))
    return pairs


def make_tokenizer(keep_single):
    if keep_single:
        # 改动①：保留单字词，仅去掉纯标点
        return lambda t: [w for w in jieba.lcut(t) if w.strip() and not punc_only(w)]
    # v2 逻辑：过滤全部单字
    return lambda t: [w for w in jieba.lcut(t) if len(w) > 1]


class PairDataset(Dataset):
    def __init__(self, pairs, word2id, tok):
        self.pairs, self.w2i, self.tok = pairs, word2id, tok

    def __len__(self):
        return len(self.pairs)

    def to_ids(self, text):
        ids = [self.w2i.get(w, 1) for w in self.tok(text)][:MAX_SEQ_LEN]
        return ids + [0] * (MAX_SEQ_LEN - len(ids))

    def __getitem__(self, i):
        s1, s2, y = self.pairs[i]
        return (torch.tensor(self.to_ids(s1)), torch.tensor(self.to_ids(s2)),
                torch.tensor(float(y)))


def build_w2v(tok, cache_path):
    if os.path.exists(cache_path):
        print(f"[Word2Vec] 加载缓存 {os.path.basename(cache_path)}")
        return Word2Vec.load(cache_path)
    print("[Word2Vec] 训练中（train+dev 语料）...")
    sents = []
    for src in ("lcqmc_train.txt", "lcqmc_dev.txt"):
        for s1, s2, _ in read_lcqmc(os.path.join(DATA_DIR, src)):
            sents.append(tok(s1)); sents.append(tok(s2))
    m = Word2Vec(sentences=sents, vector_size=EMBED_DIM, window=5,
                 min_count=2, workers=4, epochs=10, sg=1)
    m.save(cache_path)
    print(f"[Word2Vec] 完成，词表 {len(m.wv)}")
    return m


def build_vocab(pairs_all, tok, w2v, vocab_path):
    cnt = Counter()
    for s1, s2, _ in pairs_all:
        cnt.update(tok(s1)); cnt.update(tok(s2))
    w2i = {"<PAD>": 0, "<UNK>": 1}
    for w, _ in cnt.most_common(VOCAB_SIZE - 2):
        w2i[w] = len(w2i)
    emb = torch.zeros(len(w2i), EMBED_DIM)
    hit = 0
    for w, i in w2i.items():
        if w in w2v.wv:
            emb[i] = torch.tensor(w2v.wv[w]); hit += 1
    json.dump(w2i, open(vocab_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[Vocab] {len(w2i)} 词，Word2Vec 覆盖 {hit}/{len(w2i)}")
    return w2i, emb


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for s1, s2, y in loader:
            cos = torch.nn.functional.cosine_similarity(model(s1.to(DEVICE)), model(s2.to(DEVICE)), dim=1)
            correct += ((cos >= 0.5).float() == y.to(DEVICE)).sum().item()
            total += y.size(0)
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-single", action="store_true")
    ap.add_argument("--no-avgpool", action="store_true")
    ap.add_argument("--no-norm", action="store_true")
    ap.add_argument("--loss", default="bce", choices=["bce", "mse"])
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()

    keep_single = not args.no_single
    use_avg = not args.no_avgpool
    use_norm = not args.no_norm
    tok = make_tokenizer(keep_single)
    suffix = ("k" if keep_single else "n") + ("A" if use_avg else "M") + ("N" if use_norm else "-") + f"_{args.loss}"
    print(f"[配置] tag={args.tag} 单字={'保留' if keep_single else '丢弃'} "
          f"平均池化={'开' if use_avg else '关'} LayerNorm={'开' if use_norm else '关'} "
          f"损失={args.loss} epochs={args.epochs}")

    # 模型：按开关动态构建（与 textcnn_model_v3 结构一致）
    from check_system.textcnn_model_v3 import TextCNNv3
    import torch.nn.functional as F

    train_pairs = read_lcqmc(os.path.join(DATA_DIR, "lcqmc_train.txt"))
    dev_pairs = read_lcqmc(os.path.join(DATA_DIR, "lcqmc_dev.txt"))
    print(f"[数据] train {len(train_pairs)} / dev {len(dev_pairs)}")

    w2v = build_w2v(tok, os.path.join(SAVE_DIR, f"word2vec_v3_{suffix}.model"))
    w2i, emb = build_vocab(train_pairs + dev_pairs, tok,
                           w2v, os.path.join(SAVE_DIR, f"vocab_v3_{suffix}.json"))

    model = TextCNNv3(len(w2i), EMBED_DIM, [2, 3, 4], NUM_FILTERS, DROPOUT, emb).to(DEVICE)
    # 消融开关：关闭时退化为 v2 对应结构（平均池化置零 / 去掉 LayerNorm）
    if not use_avg:
        model.out_dim = NUM_FILTERS * 3
        model.norm = nn.LayerNorm(model.out_dim) if use_norm else nn.Identity()
        orig_forward = model.forward
        def fwd_noavg(x, m=model):
            e = m.embedding(x).transpose(1, 2)
            outs = []
            for c in m.convs:
                # 修正：原先写 torch.max_pool1d(torch.relu(c(e)), torch.relu(c(e)).size(-1))，
                # 每个卷积激活重复计算两次（结果正确但算力翻倍）；此处只算一次
                h = torch.relu(c(e))
                outs.append(torch.max_pool1d(h, h.size(-1)).squeeze(-1))
            o = torch.cat(outs, 1)
            return m.dropout(m.norm(o))
        model.forward = fwd_noavg
    elif not use_norm:
        model.norm = nn.Identity()

    tr_loader = DataLoader(PairDataset(train_pairs, w2i, tok), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    dv_loader = DataLoader(PairDataset(dev_pairs, w2i, tok), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    best, best_ep, wait = 0.0, 0, 0
    log = {"config": vars(args), "epochs": []}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tl = corr = tot = 0
        for s1, s2, y in tr_loader:
            s1, s2, y = s1.to(DEVICE), s2.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            cos = torch.nn.functional.cosine_similarity(model(s1), model(s2), dim=1)
            if args.loss == "bce":
                loss = F.binary_cross_entropy((cos + 1) / 2, y)   # 改动③
            else:
                loss = F.mse_loss(cos, y)
            loss.backward()
            opt.step()
            tl += loss.item()
            corr += ((cos >= 0.5).float() == y).sum().item()
            tot += y.size(0)
        vacc = evaluate(model, dv_loader)
        sched.step(vacc)
        log["epochs"].append({"epoch": ep, "loss": round(tl / len(tr_loader), 4),
                              "train_acc": round(corr / tot, 4), "dev_acc": round(vacc, 4)})
        mark = ""
        if vacc > best:
            best, best_ep, wait = vacc, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "vocab_size": len(w2i),
                        "embed_dim": EMBED_DIM, "filter_sizes": [2, 3, 4],
                        "num_filters": NUM_FILTERS, "max_seq_len": MAX_SEQ_LEN,
                        "best_acc": best, "tag": args.tag, "suffix": suffix,
                        # 补充 arch 与 vocab_file：线上 load_model 依此判断网络架构并
                        # 加载配套词表，缺失时会按 v2 架构构建导致权重形状不匹配而加载失败
                        "arch": "v3",
                        "vocab_file": f"vocab_v3_{suffix}.json",
                        "config": vars(args)},
                       os.path.join(SAVE_DIR, f"textcnn_v3_{args.tag}.pth"))
            mark = " ← best"
        else:
            wait += 1
        print(f"  ep{ep:02d} loss {tl/len(tr_loader):.4f} train {corr/tot:.4f} dev {vacc:.4f}{mark} "
              f"({time.time()-t0:.0f}s)")
        if wait >= 6:
            print(f"[早停] 连续 6 轮未提升，第 {ep} 轮停止")
            break

    log["best_acc"], log["best_epoch"] = round(best, 4), best_ep
    log["seconds"] = round(time.time() - t0, 1)
    json.dump(log, open(os.path.join(BASE_DIR, "train", f"train_log_v3_{args.tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n[完成] best dev acc = {best:.4f} @ ep{best_ep}，耗时 {time.time()-t0:.0f}s，tag={args.tag}")


if __name__ == "__main__":
    main()
