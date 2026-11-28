# -*- coding: utf-8 -*-
"""
模块：textcnn_model.py
功能：TextCNN文本特征提取模型定义（训练、推理共用，权重100%兼容）
 模型结构：嵌入层 → 多尺度卷积层 → 最大池化层 → Dropout层 → 语义特征向量
 参考文献：Kim Y. Convolutional Neural Networks for Sentence Classification[C].
           EMNLP, 2014: 1746-1751.
 主要类：
   TextCNN — TextCNN模型类，继承自torch.nn.Module
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       TextCNN 网络结构定义（推理用，与 v2/v3 训练权重兼容）
# ═════════════════════════════════════════════════════════════
import torch
import torch.nn as nn



# ── TextCNN 网络结构 ────────────────────────────────────────────────────────
#    用途：用途：嵌入层 + 多尺寸卷积核(2/3/4) + 全局最大池化 + Dropout，输出 192 维句向量
#    包含：包含：class TextCNN(nn.Module)
class TextCNN(nn.Module):
    """
    TextCNN文本卷积神经网络模型。

    模型原理：
        将文本词ID序列通过嵌入层转为词向量矩阵，使用多种尺寸的一维卷积核
        （如2、3、4）提取不同n-gram粒度的局部语义特征，经最大池化后拼接，
        最终输出固定维度的文本语义特征向量。该向量可用于：
        - 相似度计算（两文本特征向量的余弦距离）
        - 文本分类（在特征向量后接全连接层）

    参数说明：
        vocab_size (int)  — 词表大小（哈希空间大小，默认5000）
        embed_dim (int)   — 词向量维度（默认128）
        filter_sizes (list)— 卷积核尺寸列表，如[2,3,4]分别捕捉2/3/4-gram特征
        num_filters (int) — 每种卷积核的滤波器数量（默认64）
        dropout (float)   — Dropout比率，防止过拟合（默认0.5）
        pretrained_emb (torch.Tensor, optional) — 预训练词向量权重矩阵

    用法示例（推理）：
        >>> model = TextCNN(5000, 128, [2,3,4], 64, 0.5)
        >>> model.load_state_dict(torch.load("textcnn_best.pth"))
        >>> model.eval()
        >>> with torch.no_grad():
        ...     features = model(input_ids)  # input_ids: [batch, seq_len]
        ...     # features: [batch, 192] 语义特征向量
    """

    # __init__：搭建网络各层（词嵌入/多尺度卷积/池化/输出）
    def __init__(self, vocab_size, embed_dim, filter_sizes, num_filters, dropout, pretrained_emb=None):
        super().__init__()
        # 嵌入层：将词ID映射为稠密词向量，padding_idx=0表示填充位不参与训练
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # 如果提供了预训练词向量（如Word2Vec），则加载权重
        if pretrained_emb is not None:
            self.embedding.weight.data.copy_(pretrained_emb)
        # 多尺度卷积层：每个尺寸的卷积核对应一个Conv1d
        # 例如filter_sizes=[2,3,4]则创建3个卷积层，分别捕捉2/3/4-gram特征
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in filter_sizes
        ])
        # Dropout层：训练时随机丢弃神经元，防止过拟合
        self.dropout = nn.Dropout(dropout)
        # 输出特征维度 = 滤波器数量 × 卷积核种类数（如64×3=192维）
        self.out_dim = num_filters * len(filter_sizes)

    def forward(self, x):
        """
        前向传播：输入词ID序列，输出文本语义特征向量。

        参数：
            x (torch.Tensor): 输入词ID序列，形状 [batch_size, seq_len]

        返回：
            torch.Tensor: 文本语义特征向量，形状 [batch_size, out_dim]
        """
        # 嵌入层：[batch, seq_len] → [batch, seq_len, embed_dim]
        # 转置：[batch, seq_len, embed_dim] → [batch, embed_dim, seq_len]（Conv1d要求通道在前）
        emb = self.embedding(x).transpose(1, 2)

        # 多尺度卷积+池化
        conv_outs = []
        for conv in self.convs:
            # 卷积+ReLU激活：[batch, embed_dim, seq_len] → [batch, num_filters, seq_len-k+1]
            c = torch.relu(conv(emb))
            # 最大池化（over-time pooling）：在序列维度取最大值，捕捉最重要的特征
            # [batch, num_filters, seq_len-k+1] → [batch, num_filters, 1] → [batch, num_filters]
            c = torch.max_pool1d(c, c.size(-1)).squeeze(-1)
            conv_outs.append(c)

        # 拼接所有尺度的池化结果：[batch, num_filters*len(filter_sizes)]
        out = torch.cat(conv_outs, dim=1)
        # Dropout正则化
        out = self.dropout(out)
        return out  # [batch, out_dim] 文本语义特征向量
