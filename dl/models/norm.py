# -*- coding: utf-8 -*-
"""严格因果的归一化层。

为什么不用 GroupNorm / BatchNorm：
- GroupNorm 在 (C, T, V) 上统计，**跨时间**求均值方差 → 把未来帧的信息带进当前时刻，
  用更长的序列喂同一个模型，早期输出会变。这违反在线推理的因果要求。
- BatchNorm 依赖批内统计，同样不是逐样本逐时刻独立的。

做法：在每个 (t, v) 位置**只沿通道维**做 LayerNorm，统计量不跨时间，因此严格因果。
"""
import torch
import torch.nn as nn


class TimeLayerNorm(nn.Module):
    """(B, C, T) → 逐时刻沿 C 归一化。"""

    def __init__(self, ch, eps=1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(ch, eps=eps)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class NodeTimeNorm(nn.Module):
    """(B, C, T, V) → 在每个 (t, v) 处沿 C 归一化。"""

    def __init__(self, ch, eps=1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(ch, eps=eps)

    def forward(self, x):
        b, c, t, v = x.shape
        h = x.permute(0, 2, 3, 1).reshape(b * t * v, c)
        h = self.ln(h)
        return h.reshape(b, t, v, c).permute(0, 3, 1, 2).contiguous()
