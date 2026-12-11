# -*- coding: utf-8 -*-
"""因果 ST-GCN：33 个关键点为图节点，MediaPipe 官方连接为边。

与标准 ST-GCN 的两处差异（都是为了让它在**在线**场景成立）：
1. 时间卷积**只在左侧填充**，第 t 帧的输出不依赖未来帧；
2. 不做全局时间池化，取**最后一帧**的输出做分类，保证报警时刻明确。

图划分采用最简单的「邻接矩阵对称归一化 + 自连接」（D^-1/2 (A+I) D^-1/2），
不引入多子集（root/centroid/distance）划分——33 点、70 段视频的规模不需要。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import NodeTimeNorm

V = 33


def build_adjacency():
    """从 MediaPipe 官方 POSE_CONNECTIONS 生成对称邻接矩阵，含自连接，对称归一化。"""
    import mediapipe as mp
    A = np.zeros((V, V), dtype=np.float32)
    for i, j in sorted(mp.solutions.pose.POSE_CONNECTIONS):
        if i < V and j < V:
            A[i, j] = 1.0
            A[j, i] = 1.0
    A += np.eye(V, dtype=np.float32)
    deg = A.sum(axis=1)
    d_inv = 1.0 / np.sqrt(np.maximum(deg, 1e-6))
    return (d_inv[:, None] * A * d_inv[None, :]).astype(np.float32)


class CausalTemporalConv(nn.Module):
    def __init__(self, ch, k=3):
        super().__init__()
        self.pad = k - 1
        self.conv = nn.Conv2d(ch, ch, (k, 1))

    def forward(self, x):                      # (B, C, T, V)
        return self.conv(F.pad(x, (0, 0, self.pad, 0)))


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, k=3, drop=0.1):
        super().__init__()
        self.register_buffer("A", torch.from_numpy(A))
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = CausalTemporalConv(cout, k)
        self.gn1 = NodeTimeNorm(cout)
        self.gn2 = NodeTimeNorm(cout)
        self.drop = nn.Dropout(drop)
        self.res = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):                      # (B, C, T, V)
        h = torch.einsum("vw,bctw->bctv", self.A, x)
        h = self.gn1(self.gcn(h))
        h = self.tcn(h)
        h = self.gn2(h)
        return self.drop(F.gelu(h + self.res(x)))


class STGCN(nn.Module):
    def __init__(self, in_ch=7, n_classes=3, widths=(64, 64, 64), drop=0.2):
        super().__init__()
        A = build_adjacency()
        self.blocks = nn.Sequential(*[
            STGCNBlock(in_ch if i == 0 else widths[i - 1], w, A, drop=drop)
            for i, w in enumerate(widths)
        ])
        self.head = nn.Linear(widths[-1], n_classes)

    def forward(self, x, mask=None):           # x (B, C, T, V)
        if mask is not None:
            x = x * mask.unsqueeze(1).to(x.dtype)
        h = self.blocks(x)
        h = h[:, :, -1]                        # 取最后一帧（因果）
        return self.head(h.mean(dim=2))

    def forward_sequence(self, x, mask=None):
        """返回 (B, T, n_classes)：每个时刻单独出 logits，用于因果性测试。"""
        if mask is not None:
            x = x * mask.unsqueeze(1).to(x.dtype)
        h = self.blocks(x)                      # (B, C, T, V)
        h = h.mean(dim=3)                       # (B, C, T)
        return self.head(h.transpose(1, 2))     # (B, T, n_classes)


def adjacency_info():
    A = build_adjacency()
    nz = int((A > 0).sum()) - V
    deg = (A > 0).sum(axis=1)
    return {"nodes": V, "directed_edges_x2": nz, "isolated": int((deg <= 1).sum()),
            "min_deg": int(deg.min()), "max_deg": int(deg.max())}
