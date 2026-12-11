# -*- coding: utf-8 -*-
"""按「秒」建窗、按序列分折、带掩码。禁止先切窗再随机划分。

因果性约定：时间 t 的窗口只覆盖 [t-W+1, t]，不含任何未来帧。
标签约定：窗口标签取**窗末帧**的三类标签（见 pose_source.sequence_label_table），
         这样「在线检测」与「离线评估」口径一致：在看完全部历史之后判断当前状态。
"""
from dataclasses import dataclass
from typing import List

import numpy as np

from .. import config as C
from . import features, pose_source


@dataclass
class Window:
    seq: str
    start: int      # 含
    end: int        # 含，且 = 窗末帧
    label: int
    fold: int


def _labels_for(seqs):
    return pose_source.sequence_label_table(seqs)


def build_index(seqs, win_sec=2.0, stride_sec=0.5, min_pose_frac=0.5):
    """返回 (windows, dropped)。dropped 记录被丢弃窗口的原因计数。"""
    dropped = {"unlabeled": 0, "low_pose": 0, "too_short": 0}
    windows: List[Window] = []
    labels = _labels_for(seqs)

    for seq, lab in zip(seqs, labels):
        fps = seq.fps
        W = max(2, int(round(win_sec * fps)))
        S = max(1, int(round(stride_sec * fps)))
        if seq.n_frames < W:
            dropped["too_short"] += seq.n_frames
            continue
        for end in range(W - 1, seq.n_frames, S):
            y = int(lab[end])
            if y < 0:
                dropped["unlabeled"] += 1
                continue
            start = end - W + 1
            pose_frac = float(seq.frame_ok[start:end + 1].mean())
            if pose_frac < min_pose_frac:
                dropped["low_pose"] += 1
                continue
            windows.append(Window(seq.name, start, end, y, seq.fold))
    return windows, dropped


def stats(windows):
    """按类别 × 折统计，便于确认没有某折缺类。"""
    out = {}
    for w in windows:
        out.setdefault(w.label, {}).setdefault(w.fold, 0)
        out[w.label][w.fold] += 1
    return out


def fold_split(windows, fold):
    tr = [w for w in windows if w.fold != fold]
    va = [w for w in windows if w.fold == fold]
    return tr, va


def class_weights(windows):
    """按样本数反比给权重（用于 TCN 的 CrossEntropyLoss）。"""
    cnt = np.zeros(len(C.CLASS_NAMES), dtype=np.float64)
    for w in windows:
        cnt[w.label] += 1
    cnt = np.maximum(cnt, 1.0)
    w = cnt.sum() / (len(cnt) * cnt)
    return w.astype(np.float32)


class WindowDataset:
    """惰性数据集：只存窗口索引，取样本时才生成张量（避免 12k 窗口常驻内存）。"""

    def __init__(self, seqs, windows, mode="rich", flat=False):
        self.seq_map = {s.name: s for s in seqs}
        self.windows = windows
        self.mode = mode
        self.flat = flat

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        w = self.windows[i]
        seq = self.seq_map[w.seq]
        if self.flat:
            arr = features.flat_tensor(seq, self.mode)[w.start:w.end + 1]
            return arr.astype(np.float32), w.label, w
        arr, mask = features.node_tensor(seq, self.mode)
        return (arr[w.start:w.end + 1].astype(np.float32),
                mask[w.start:w.end + 1], w.label, w)
