# -*- coding: utf-8 -*-
"""
模块：textcnn_model_v3.py
功能：TextCNN 改进版（v3）特征提取模型。与 v2 的差异：

  1. 池化层由「仅最大池化」改为「最大池化 + 平均池化」双路拼接。
     最大池化只保留最强响应，易使不同文本的特征向量趋同（余弦饱和）；
     平均池化保留整体响应强度，二者拼接可增强文本间的区分度。

  2. 支持输出端 LayerNorm 归一化（可选）。
     v2 中 ReLU 输出恒非负，句向量两两余弦普遍集中在 0.8~1.0（实测中位数 0.87），
     阈值判别失效；LayerNorm 将特征重新中心化、标准化，使余弦分布重新展开。

  3. 上述两项能力均以构造参数（use_avg_pool / use_norm）控制，
     消融实验与生产推理共用同一实现，不再需要运行时替换 forward。

  其余结构（嵌入层、多尺度一维卷积、Dropout、孪生余弦相似度输出）与 v2 保持一致，
  以保证与既有融合策略、题库掩码、重复片段定位等模块接口不变。

  ⚠ 本文件为独立新增模块，v2 的 textcnn_model.py 保持不变，供线上系统继续加载旧权重。
"""

# ═════════════════════ 本文件功能区块总览 ═════════════════════
#  一       TextCNNv3 网络结构定义（对照实验与线上推理共用）
# ═════════════════════════════════════════════════════════════
import torch
import torch.nn as nn



# ── TextCNNv3 网络结构 ────────────────────────────────────────────────────────
#    用途：用途：v3.1 架构（词表规模 30000、语义全切分开关），与 textcnn_model.py 结构对齐以兼容线上加载
#    包含：包含：class TextCNNv3(nn.Module)
class TextCNNv3(nn.Module):
    """
    TextCNN 改进版：
        嵌入层 → 多尺度一维卷积（k=2/3/4）→ 最大池化（可选叠加平均池化）
        → 可选 LayerNorm → Dropout → 语义特征向量

    参数：
        vocab_size (int)   — 词表大小
        embed_dim (int)    — 词向量维度
        filter_sizes (list)— 卷积核尺寸列表
        num_filters (int)  — 每种卷积核的滤波器数量
        dropout (float)    — Dropout 比率
        pretrained_emb (Tensor, optional) — Word2Vec 初始化的嵌入矩阵
        use_avg_pool (bool)— 是否启用平均池化支路（False 时退化为 v2 的单路最大池化）
        use_norm (bool)    — 是否启用输出 LayerNorm（False 时以 Identity 占位）

    说明：
        参数化设计使消融实验（逐项关闭池化 / LayerNorm）与线上推理共用同一份实现，
        避免通过替换实例 forward 方法完成消融——后者不可序列化、难以静态检查，
        且在并发推理时存在状态不一致的风险。
    """

    def __init__(self, vocab_size, embed_dim, filter_sizes, num_filters, dropout,
                 pretrained_emb=None, use_avg_pool=True, use_norm=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_emb is not None:
            self.embedding.weight.data.copy_(pretrained_emb)

        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in filter_sizes
        ])

        self.use_avg_pool = use_avg_pool
        self.use_norm = use_norm
        # 单路池化时维度为 num_filters × 卷积核种类数；双路池化时翻倍
        self.out_dim = num_filters * len(filter_sizes) * (2 if use_avg_pool else 1)
        # LayerNorm：解决 v2 中特征恒非负导致的余弦饱和
        self.norm = nn.LayerNorm(self.out_dim) if use_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        前向传播：输入词ID序列，输出语义特征向量。

        参数：
            x (Tensor): 词ID序列 [batch, seq_len]

        返回：
            Tensor: 语义特征向量 [batch, out_dim]
        """
        emb = self.embedding(x).transpose(1, 2)   # [B, E, L]

        outs = []
        for conv in self.convs:
            c = torch.relu(conv(emb))             # [B, F, L-k+1]
            # 最大池化：保留最强局部响应
            outs.append(torch.max_pool1d(c, c.size(-1)).squeeze(-1))
            if self.use_avg_pool:
                # 平均池化：保留整体响应强度
                outs.append(torch.avg_pool1d(c, c.size(-1)).squeeze(-1))

        out = torch.cat(outs, dim=1)              # [B, F*n] 或 [B, F*n*2]
        out = self.norm(out)                      # 中心化 + 标准化，展开余弦分布
        out = self.dropout(out)
        return out

    @classmethod
    def from_checkpoint(cls, checkpoint, vocab_size, pretrained_emb=None):
        """按训练产出的 checkpoint 元数据重建网络结构。

        训练脚本将结构开关记录于 checkpoint["config"]（no_avgpool / no_norm），
        此处还原为构造参数，保证「训练时结构」与「推理时结构」严格一致。

        参数：
            checkpoint (dict): torch.load 读取的权重字典
            vocab_size (int) : 词表大小，应与 checkpoint["vocab_size"] 相等
            pretrained_emb (Tensor, optional): 预训练嵌入矩阵，推理阶段通常为 None

        返回：
            TextCNNv3: 已构建但尚未载入权重的网络
        """
        cfg = checkpoint.get("config") or {}
        return cls(
            vocab_size=vocab_size,
            embed_dim=checkpoint.get("embed_dim", 128),
            filter_sizes=checkpoint.get("filter_sizes", [2, 3, 4]),
            num_filters=checkpoint.get("num_filters", 64),
            dropout=checkpoint.get("dropout", 0.3),
            pretrained_emb=pretrained_emb,
            use_avg_pool=not cfg.get("no_avgpool", False),
            use_norm=not cfg.get("no_norm", False),
        )
