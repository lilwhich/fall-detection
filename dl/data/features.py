# -*- coding: utf-8 -*-
"""因果特征增强。所有派生量只用当前帧与历史帧，绝不使用未来帧。

为什么保留原始坐标：整体下坠（人往画面下方移动）是跌倒的关键信号，
若只给「相对髋部 + 尺度归一化」的坐标，这个信息会被抹掉。因此同时保留：
    x, y           原始归一化坐标（相对画面）
    nx, ny         相对髋中心、按躯干长归一化（跨尺度一致）
    vx, vy         原始坐标的一阶差分（因果）
    ax, ay         二阶差分（因果）
"""
import numpy as np

from .. import config as C

CHANNELS = {
    "basic": ("x", "y", "vis"),
    "rich": ("x", "y", "vis", "vx", "vy", "nx", "ny"),
    "full": ("x", "y", "vis", "vx", "vy", "ax", "ay", "nx", "ny", "speed"),
}


def valid_mask(seq):
    """(T, 33) bool：可见度达标且坐标有限。"""
    return (seq.vis > C.VIS_OK) & np.isfinite(seq.kp[:, :, 0])


def hip_center(seq, mask):
    """(T, 2) 髋中心；髋部无效时退化为全部有效点的均值，仍无效则 NaN。"""
    t = seq.n_frames
    out = np.full((t, 2), np.nan, dtype=np.float32)
    for i in range(t):
        m = mask[i]
        if m[C.L_HIP] and m[C.R_HIP]:
            out[i] = (seq.kp[i, C.L_HIP] + seq.kp[i, C.R_HIP]) / 2.0
        elif m.any():
            out[i] = seq.kp[i, m].mean(axis=0)
    return out


def torso_scale(seq, mask):
    """(T,) 躯干长（肩中点到髋中点距离），用作尺度归一化；缺失时退回有效点包围盒高度。"""
    t = seq.n_frames
    out = np.full(t, np.nan, dtype=np.float32)
    for i in range(t):
        m = mask[i]
        if m[C.L_SHO] and m[C.R_SHO] and m[C.L_HIP] and m[C.R_HIP]:
            sho = (seq.kp[i, C.L_SHO] + seq.kp[i, C.R_SHO]) / 2.0
            hip = (seq.kp[i, C.L_HIP] + seq.kp[i, C.R_HIP]) / 2.0
            d = float(np.linalg.norm(sho - hip))
            if d > 1e-3:
                out[i] = d
                continue
        if m.sum() >= 3:
            ys = seq.kp[i, m][:, 1]
            h = float(ys.max() - ys.min())
            if h > 1e-3:
                out[i] = h
    return out


def _diff_causal(arr):
    """沿时间轴一阶差分，首帧为 0，任一帧缺失则记 NaN（不插值）。"""
    d = np.full_like(arr, np.nan)
    if arr.shape[0] < 2:
        return d
    d[1:] = arr[1:] - arr[:-1]
    d[0] = 0.0
    return d


def node_tensor(seq, mode="rich"):
    """返回 (T, C, 33) 特征张量 与 (T, 33) 有效掩码。缺失点保持 NaN。"""
    if mode not in CHANNELS:
        raise ValueError("未知通道组合: %s" % mode)
    mask = valid_mask(seq)
    kp = seq.kp                                   # (T,33,2)
    hip = hip_center(seq, mask)                   # (T,2)
    scale = torso_scale(seq, mask)                # (T,)
    scale = np.where(np.isfinite(scale) & (scale > 1e-3), scale, 1.0)

    nx = (kp[:, :, 0] - hip[:, None, 0]) / scale[:, None]
    ny = (kp[:, :, 1] - hip[:, None, 1]) / scale[:, None]
    vx = _diff_causal(kp[:, :, 0])
    vy = _diff_causal(kp[:, :, 1])
    ax = _diff_causal(vx)
    ay = _diff_causal(vy)
    speed = np.sqrt(vx ** 2 + vy ** 2) * seq.fps     # 归一化坐标/秒

    table = {
        "x": kp[:, :, 0], "y": kp[:, :, 1], "vis": seq.vis,
        "vx": vx * seq.fps, "vy": vy * seq.fps,     # 统一换算成「每秒」变化量
        "ax": ax * (seq.fps ** 2), "ay": ay * (seq.fps ** 2),
        "nx": nx, "ny": ny, "speed": speed,
    }
    chans = [np.where(mask, table[c], np.nan) for c in CHANNELS[mode]]
    arr = np.stack(chans, axis=1)                   # (T, C, 33)
    return arr.astype(np.float32), mask


def flat_tensor(seq, mode="rich"):
    """(T, 33*C + 4) 展平特征，供 TCN 方案 B 使用。附带 4 个全局量。"""
    arr, mask = node_tensor(seq, mode)
    t, c, n = arr.shape
    flat = np.transpose(arr, (0, 2, 1)).reshape(t, n * c)
    hip = hip_center(seq, mask)
    scale = torso_scale(seq, mask)
    glob = np.stack([
        hip[:, 1],                                   # 髋中心 y（下坠信息）
        np.where(np.isfinite(scale), scale, np.nan),
        mask.sum(axis=1).astype(np.float32),         # 有效点数
        seq.vis.mean(axis=1).astype(np.float32),     # 平均可见度
    ], axis=1)
    return np.concatenate([flat, glob], axis=1).astype(np.float32)


def channel_names(mode="rich"):
    return ["%s@%d" % (c, j) for c in CHANNELS[mode] for j in range(33)] + \
           ["hip_y", "torso_len", "n_valid", "vis_mean"]
