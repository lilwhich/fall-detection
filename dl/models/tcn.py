# -*- coding: utf-8 -*-
"""因果 TCN：所有卷积只在左侧填充，第 t 个时间点的输出只依赖 ≤ t 的输入。

结构（轻量，参数量约 0.1~0.2 M，面向 CPU）::

    Linear(in_dim -> ch) 逐帧投影
    → 4 个残差块（dilation 1/2/4/8，kernel 3，左侧填充）
    → GroupNorm + 取最后时间点 → Linear(ch -> n_classes)

为什么取最后时间点而不是全局池化：在线推理时只有历史，取末帧输出即可直接上线；
全局平均会让早期帧影响当前判断，虽仍是因果的，但会让「报警时刻」模糊。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import TimeLayerNorm


class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, k=3, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)

    def forward(self, x):                      # (B, C, T)
        return self.conv(F.pad(x, (self.pad, 0)))


class Block(nn.Module):
    def __init__(self, ch, k=3, dilation=1, drop=0.1):
        super().__init__()
        self.c1 = CausalConv1d(ch, ch, k, dilation)
        self.c2 = CausalConv1d(ch, ch, k, dilation)
        self.n1 = TimeLayerNorm(ch)
        self.n2 = TimeLayerNorm(ch)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.drop(F.gelu(self.n2(self.c2(h))))
        return x + h


class TCN(nn.Module):
    def __init__(self, in_dim, n_classes=3, ch=64, dilations=(1, 2, 4, 8), drop=0.2):
        super().__init__()
        self.proj = nn.Linear(in_dim, ch)
        self.blocks = nn.Sequential(*[Block(ch, 3, d, drop) for d in dilations])
        self.norm = TimeLayerNorm(ch)
        self.head = nn.Linear(ch, n_classes)

    def forward(self, x, mask=None):           # (B, T, F)；mask 仅为统一接口，TCN 不使用
        h = self.proj(x).transpose(1, 2)       # (B, ch, T)
        h = self.blocks(h)
        h = self.norm(h)[:, :, -1]             # 只取最后时间点（因果）
        return self.head(h)

    def forward_sequence(self, x):
        """返回 (B, T, n_classes)，用于因果性测试：第 t 个输出只应依赖 ≤ t。"""
        h = self.proj(x).transpose(1, 2)
        h = self.blocks(h)
        h = self.norm(h).transpose(1, 2)       # (B, T, ch)
        return self.head(h)

    def receptive_field(self, k=3):
        return 1 + sum((k - 1) * d for d in (1, 2, 4, 8))


class MLP(nn.Module):
    """非时序基线：窗口内 mean+std 池化后接两层全连接。

    池化只在窗口内（历史）进行，因此仍是因果的；但它无法区分时序模式，
    用来回答「涨点到底来自时序建模，还是仅仅来自参数量」。
    """

    def __init__(self, in_dim, n_classes=3, hidden=128, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * 2, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x, mask=None):           # (B, T, F)
        pooled = torch.cat([x.mean(dim=1), x.std(dim=1)], dim=1)
        return self.net(pooled)
