# -*- coding: utf-8 -*-
"""
模块：train_textcnn_v2.py
功能：TextCNN中文文本相似度模型训练脚本
训练流程：
   1. 读取哈工大LCQMC数据集（训练集+验证集）
   2. 训练Word2Vec词向量（或加载已有模型）
   3. 构建词表和预训练嵌入矩阵
   4. 构建TextCNN模型（嵌入层→多尺度卷积→池化→特征向量）
   5. 对比学习训练：两文本特征向量的余弦相似度与标签计算MSE损失
   6. 保存最佳模型权重和训练曲线
   7. 输出训练日志JSON供前端展示
 命令行用法：
   python train_textcnn_v2.py [epochs] [lr] [filter_sizes]
   示例：
     python train_textcnn_v2.py 10 0.001 2,3,4   # 默认参数
     python train_textcnn_v2.py 20 0.0005 2,3     # 自定义参数
数据集格式（LCQMC，制表符分隔）：
  句子A\\t句子B\\t标签(0/1)
  标签1表示语义相似，0表示不相似

⚠ 状态：历史版本（v2 基线），保留用于论文中的版本演进对照与消融复现。
  线上模型、页面训练与对照实验均由 train_v31.py（v3.1）产出。
  本脚本仅最大池化、且训练时丢弃单字词，与 v3.1 结构不同，
  其产出权重对应 checkpoint 的 arch=v2，由线上按 v2 架构加载。
"""
# 论文支撑：v2 版本训练脚本（第 4 章模型迭代演进对照）
import os
import sys
import json
import time
import jieba
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from gensim.models import Word2Vec
import matplotlib
matplotlib.use("Agg")  # 无界面后端，服务器环境下绘图
import matplotlib.pyplot as plt

# 中文字体配置（防止图表中文乱码）
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ── 路径配置 ────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
DATA_DIR = os.path.join(BASE_DIR, "data", "dataset")              # 数据集目录
TRAIN_PATH = os.path.join(DATA_DIR, "lcqmc_train.txt")    # 训练集路径
DEV_PATH = os.path.join(DATA_DIR, "lcqmc_dev.txt")        # 验证集路径
SAVE_DIR = os.path.join(BASE_DIR, "model_save")           # 模型保存目录
LOG_DIR = os.path.join(BASE_DIR, "train", "train_logs")   # 训练曲线保存目录
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── 超参数配置 ───────────────────────────────────────────────────────
VOCAB_SIZE = int(os.environ.get("TXTCNN_VOCAB_SIZE", 30000))  # 词表大小；复现论文 v2 基线时设 TXTCNN_VOCAB_SIZE=10000
EMBED_DIM = 128         # 词向量维度
NUM_FILTERS = 64        # 每种卷积核的滤波器数量
DROPOUT = 0.3           # Dropout比率
MAX_SEQ_LEN = 32        # 最大序列长度（超过截断，不足补0）
BATCH_SIZE = 64         # 批次大小
EPOCHS = 30             # 训练轮数（默认与当前最优配置一致：v3.1 线上权重为 30 轮）
LR = 0.001              # 学习率
# 自动选择设备：有GPU用CUDA，否则用CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 命令行参数解析 ─────────────────────────────────────────────────────
# 支持通过命令行覆盖超参数：python train_textcnn_v2.py [epochs] [lr] [filter_sizes]
if len(sys.argv) >= 2:
    try:
        EPOCHS = int(sys.argv[1])
    except:
        pass
if len(sys.argv) >= 3:
    try:
        LR = float(sys.argv[2])
    except:
        pass
# 卷积核尺寸，默认[2,3,4]，可通过命令行传 "2" "2,3" "2,3,4"
FILTER_SIZES = [2, 3, 4]
if len(sys.argv) >= 4:
    try:
        FILTER_SIZES = [int(x) for x in sys.argv[3].split(",")]
    except:
        pass

# 卷积核标签（用于文件名区分不同参数的模型）
FILTER_TAG = "_".join(str(x) for x in FILTER_SIZES)


# ── 数据读取 ────────────────────────────────────────────────────────
def read_lcqmc(file_path):
    """
    读取LCQMC格式的数据集文件。

    参数：
        file_path (str): 数据集文件路径，每行格式为"句子A\\t句子B\\t标签"

    返回：
        list[tuple]: [(句子A, 句子B, 标签int), ...]
    """
    pairs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            s1, s2, label = parts
            pairs.append((s1, s2, int(label)))
    return pairs


def tokenize(text):
    """
    jieba分词并过滤单字词。

    参数：
        text (str): 原始中文文本

    返回：
        list[str]: 分词结果
    """
    return [w for w in jieba.lcut(text) if len(w) > 1]


# ── Word2Vec词向量训练 ───────────────────────────────────────────────
def train_word2vec(train_pairs, dev_pairs):
    """
    训练或加载Word2Vec词向量模型。
    如果已存在训练好的模型则直接加载，否则使用Skip-gram算法在LCQMC语料上训练。

    参数：
        train_pairs (list): 训练集句子对
        dev_pairs (list): 验证集句子对

    返回：
        gensim.models.Word2Vec: 训练好的词向量模型
    """
    w2v_path = os.path.join(SAVE_DIR, "word2vec.model")
    if os.path.exists(w2v_path):
        print("[Word2Vec] 加载已有词向量模型...")
        return Word2Vec.load(w2v_path)

    print("[Word2Vec] 开始训练词向量...")
    # 收集所有句子作为训练语料
    sentences = []
    for s1, s2, _ in train_pairs + dev_pairs:
        sentences.append(tokenize(s1))
        sentences.append(tokenize(s2))

    # Skip-gram模型训练词向量
    w2v_model = Word2Vec(
        sentences=sentences,
        vector_size=EMBED_DIM,  # 词向量维度
        window=5,               # 上下文窗口大小
        min_count=2,            # 最小词频
        workers=4,              # 并行线程数
        epochs=10,              # 训练轮数
        sg=1,                   # 1=Skip-gram, 0=CBOW
    )
    w2v_model.save(w2v_path)
    print(f"[Word2Vec] 训练完成，词表大小: {len(w2v_model.wv)}")
    return w2v_model


# ── 构建词表 ────────────────────────────────────────────────────────
def build_vocab(train_pairs, dev_pairs, w2v_model):
    """
    构建词表并生成预训练嵌入矩阵。
    词表按词频排序，取前VOCAB_SIZE个词；用Word2Vec权重初始化嵌入矩阵。

    参数：
        train_pairs (list): 训练集
        dev_pairs (list): 验证集
        w2v_model: Word2Vec模型

    返回：
        tuple: (word2id词表字典, embedding_matrix嵌入矩阵Tensor)
    """
    counter = Counter()
    for s1, s2, _ in train_pairs + dev_pairs:
        counter.update(tokenize(s1))
        counter.update(tokenize(s2))

    # 0=PAD填充, 1=UNK未登录词
    word2id = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counter.most_common(VOCAB_SIZE - 2):
        word2id[word] = len(word2id)

    # 用Word2Vec权重初始化嵌入矩阵
    embedding_matrix = torch.zeros(len(word2id), EMBED_DIM)
    hit = 0
    for word, idx in word2id.items():
        if word in w2v_model.wv:
            embedding_matrix[idx] = torch.tensor(w2v_model.wv[word])
            hit += 1
    print(f"[Vocab] 词表大小: {len(word2id)}, Word2Vec覆盖率: {hit}/{len(word2id)}")

    # 保存词表为JSON（推理时使用）
    vocab_path = os.path.join(SAVE_DIR, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(word2id, f, ensure_ascii=False)
    return word2id, embedding_matrix


# ── 数据集类 ────────────────────────────────────────────────────────
class PairDataset(Dataset):
    """
    文本对数据集，继承torch.utils.data.Dataset。
    将LCQMC句子对转换为模型可输入的词ID张量。

    参数：
        pairs (list): 句子对列表
        word2id (dict): 词表映射
    """

    # __init__：保存句对列表与词表映射
    def __init__(self, pairs, word2id):
        self.pairs = pairs
        self.word2id = word2id

    def __len__(self):
        """返回数据集样本数"""
        return len(self.pairs)

    def text_to_ids(self, text):
        """
        将文本转换为词ID序列，截断/补全到MAX_SEQ_LEN。

        参数：
            text (str): 原始文本

        返回：
            list[int]: 词ID序列
        """
        words = tokenize(text)
        ids = [self.word2id.get(w, 1) for w in words]  # 未登录词映射为UNK(1)
        if len(ids) > MAX_SEQ_LEN:
            ids = ids[:MAX_SEQ_LEN]
        else:
            ids += [0] * (MAX_SEQ_LEN - len(ids))  # PAD(0)补全
        return ids

    def __getitem__(self, idx):
        """
        获取单个样本，返回(句子A的词ID, 句子B的词ID, 相似度标签)。
        """
        s1, s2, label = self.pairs[idx]
        return (
            torch.tensor(self.text_to_ids(s1), dtype=torch.long),
            torch.tensor(self.text_to_ids(s2), dtype=torch.long),
            torch.tensor(label, dtype=torch.float),
        )


# ── TextCNN特征提取模型 ───────────────────────────────────────────────
class TextCNN(nn.Module):
    """
    TextCNN文本特征提取模型（训练用，与check_system/textcnn_model.py结构一致）。

    参数：
        vocab_size (int): 词表大小
        embed_dim (int): 词向量维度
        filter_sizes (list): 卷积核尺寸列表
        num_filters (int): 每种卷积核的滤波器数
        dropout (float): Dropout比率
        pretrained_emb (Tensor): 预训练词向量权重
    """

    # __init__：搭建训练用 TextCNN（与 textcnn_model.py 结构一致，保证权重可复用）
    def __init__(self, vocab_size, embed_dim, filter_sizes, num_filters, dropout, pretrained_emb=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_emb is not None:
            self.embedding.weight.data.copy_(pretrained_emb)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.out_dim = num_filters * len(filter_sizes)

    def forward(self, x):
        """前向传播：输入词ID序列，输出语义特征向量"""
        emb = self.embedding(x).transpose(1, 2)
        conv_outs = []
        for conv in self.convs:
            c = torch.relu(conv(emb))
            c = torch.max_pool1d(c, c.size(-1)).squeeze(-1)
            conv_outs.append(c)
        out = torch.cat(conv_outs, dim=1)
        out = self.dropout(out)
        return out


# ── 损失函数 ────────────────────────────────────────────────────────
def cosine_loss(v1, v2, labels):
    """
    余弦相似度损失函数（对比学习）。
    计算两文本特征向量的余弦相似度，与标签(0/1)计算MSE均方误差。

    参数：
        v1 (Tensor): 文本A的特征向量 [batch, dim]
        v2 (Tensor): 文本B的特征向量 [batch, dim]
        labels (Tensor): 相似度标签 [batch]，1=相似，0=不相似

    返回：
        tuple: (loss损失值, cos余弦相似度)
    """
    cos = nn.functional.cosine_similarity(v1, v2, dim=1)
    loss = nn.functional.mse_loss(cos, labels)
    return loss, cos


# ── 训练/验证函数 ─────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer):
    """
    训练一个epoch。

    参数：
        model: TextCNN模型
        loader: 训练数据DataLoader
        optimizer: 优化器

    返回：
        tuple: (平均损失, 准确率)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for s1, s2, label in loader:
        s1, s2, label = s1.to(DEVICE), s2.to(DEVICE), label.to(DEVICE)
        optimizer.zero_grad()       # 清空梯度
        v1 = model(s1)              # 文本A特征向量
        v2 = model(s2)              # 文本B特征向量
        loss, cos = cosine_loss(v1, v2, label)  # 计算损失
        loss.backward()             # 反向传播
        optimizer.step()            # 更新参数
        total_loss += loss.item()
        pred = (cos >= 0.5).float()  # 余弦相似度≥0.5判定为相似
        correct += (pred == label).sum().item()
        total += label.size(0)
    return total_loss / len(loader), correct / total


def val_epoch(model, loader):
    """
    验证一个epoch（不更新参数）。

    参数：
        model: TextCNN模型
        loader: 验证数据DataLoader

    返回：
        tuple: (平均损失, 准确率)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():  # 不计算梯度
        for s1, s2, label in loader:
            s1, s2, label = s1.to(DEVICE), s2.to(DEVICE), label.to(DEVICE)
            v1 = model(s1)
            v2 = model(s2)
            loss, cos = cosine_loss(v1, v2, label)
            total_loss += loss.item()
            pred = (cos >= 0.5).float()
            correct += (pred == label).sum().item()
            total += label.size(0)
    return total_loss / len(loader), correct / total


# ── 绘制训练曲线 ──────────────────────────────────────────────────────
def draw_curves(loss_list, acc_list, val_loss_list, val_acc_list, tag):
    """
    绘制训练/验证的Loss和Accuracy曲线并保存为PNG图片。

    参数：
        loss_list (list): 每epoch训练损失
        acc_list (list): 每epoch训练准确率
        val_loss_list (list): 每epoch验证损失
        val_acc_list (list): 每epoch验证准确率
        tag (str): 卷积核标签（用于文件名）
    """
    epochs = list(range(1, len(loss_list) + 1))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

    # Loss曲线
    ax1.plot(epochs, loss_list, "r-o", label="训练Loss")
    ax1.plot(epochs, val_loss_list, "b-o", label="验证Loss")
    ax1.set_title(f"Loss变化曲线 (卷积核:{tag})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy曲线
    ax2.plot(epochs, acc_list, "r-o", label="训练Acc")
    ax2.plot(epochs, val_acc_list, "b-o", label="验证Acc")
    ax2.set_title(f"准确率变化曲线 (卷积核:{tag})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(LOG_DIR, f"train_curve_{tag}.png")
    plt.savefig(save_path, dpi=150)
    # 同时保存一份默认文件名，供前端查看
    default_path = os.path.join(LOG_DIR, "train_curve.png")
    plt.savefig(default_path, dpi=150)
    plt.close()
    print(f"[Curve] 训练曲线已保存: {save_path}")


# ── 主函数 ─────────────────────────────────────────────────────────
def main():
    """
    训练主函数，执行完整训练流程：
    1. 读取LCQMC数据集
    2. 训练/加载Word2Vec词向量
    3. 构建词表和嵌入矩阵
    4. 创建DataLoader
    5. 构建TextCNN模型和Adam优化器
    6. 训练循环（每epoch验证并保存最佳模型）
    7. 绘制训练曲线
    8. 保存训练日志JSON
    """
    print(f"[Config] 设备: {DEVICE}, 卷积核: {FILTER_SIZES}, Epochs: {EPOCHS}, LR: {LR}")

    # 1. 读取数据
    print("[Data] 读取LCQMC数据集...")
    train_pairs = read_lcqmc(TRAIN_PATH)
    dev_pairs = read_lcqmc(DEV_PATH)
    print(f"[Data] 训练集: {len(train_pairs)}, 验证集: {len(dev_pairs)}")

    # 2. 训练Word2Vec
    t_w2v_start = time.time()
    w2v_model = train_word2vec(train_pairs, dev_pairs)
    w2v_seconds = round(time.time() - t_w2v_start, 1)
    print(f"[Timing] Word2Vec 训练耗时: {w2v_seconds} 秒")

    # 3. 构建词表
    word2id, embedding_matrix = build_vocab(train_pairs, dev_pairs, w2v_model)

    # 4. 构建DataLoader
    train_dataset = PairDataset(train_pairs, word2id)
    dev_dataset = PairDataset(dev_pairs, word2id)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 5. 构建模型
    model = TextCNN(
        vocab_size=len(word2id),
        embed_dim=EMBED_DIM,
        filter_sizes=FILTER_SIZES,
        num_filters=NUM_FILTERS,
        dropout=DROPOUT,
        pretrained_emb=embedding_matrix,
    ).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 6. 训练循环
    t_train_start = time.time()
    best_acc = 0.0
    loss_list, acc_list = [], []
    val_loss_list, val_acc_list = [], []

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer)
        val_loss, val_acc = val_epoch(model, dev_loader)

        loss_list.append(train_loss)
        acc_list.append(train_acc)
        val_loss_list.append(val_loss)
        val_acc_list.append(val_acc)

        print(f"[Epoch {epoch}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        # 保存验证准确率最高的模型
        if val_acc > best_acc:
            best_acc = val_acc
            model_path = os.path.join(SAVE_DIR, f"textcnn_best_{FILTER_TAG}.pth")
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab_size": len(word2id),
                "vocab_file": "vocab.json",                  # 权重自带词表文件名，加载时同源匹配
                "arch": "v2",
                "embed_dim": EMBED_DIM,
                "filter_sizes": FILTER_SIZES,
                "num_filters": NUM_FILTERS,
                "dropout": DROPOUT,
                "max_seq_len": MAX_SEQ_LEN,
                "best_acc": best_acc,
            }, model_path)
            print(f"  -> 保存最佳模型 (Val Acc: {best_acc:.4f})")

    # 7. 绘制曲线
    train_seconds = round(time.time() - t_train_start, 1)
    print(f"[Timing] TextCNN 训练耗时: {train_seconds} 秒（{EPOCHS} epoch）")
    draw_curves(loss_list, acc_list, val_loss_list, val_acc_list, FILTER_TAG)

    # 8. 保存训练日志JSON（供前端"查看训练曲线图"功能读取）
    log_data = {
        "loss": loss_list,
        "acc": acc_list,
        "val_loss": val_loss_list,
        "val_acc": val_acc_list,
        "best_acc": best_acc,
        "filter_sizes": FILTER_SIZES,
        "epochs": EPOCHS,
        "lr": LR,
        "timing": {
            "word2vec_sec": w2v_seconds,
            "train_sec": train_seconds,
            "total_sec": round(w2v_seconds + train_seconds, 1),
        },
    }
    tag_log_path = os.path.join(BASE_DIR, "train", f"train_log_{FILTER_TAG}.json")
    with open(tag_log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    # 默认卷积核[2,3,4]同步到train_log.json，供前端读取
    if FILTER_SIZES == [2, 3, 4]:
        log_path = os.path.join(BASE_DIR, "train", "train_log.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(f"\n[Done] 训练完成！最佳验证准确率: {best_acc:.4f}")
    print(f"[Done] 模型保存: {os.path.join(SAVE_DIR, f'textcnn_best_{FILTER_TAG}.pth')}")
    return best_acc


if __name__ == "__main__":
    main()
