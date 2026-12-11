# -*- coding: utf-8 -*-
"""深度学习侧（TCN / ST-GCN）。与规则引擎解耦，不改动 fall_detect.py。

模块划分::

    dl/data/pose_source.py   读 cache/kp（33 点）+ 官方逐帧标签，唯一数据入口
    dl/data/features.py      因果特征增强（髋中心相对化、尺度归一化、速度、加速度）
    dl/data/window.py        按「秒」建窗、先分折再切窗、掩码与标签
    dl/models/               TCN / ST-GCN / MLP
    dl/train.py              统一训练入口
    dl/evaluate.py           统一评价口径
"""
from . import config  # noqa: F401
