# -*- coding: utf-8 -*-
"""骨架序列数据源：`cache/kp/*.json`（33 点）+ 官方逐帧标注（-1/0/1）。

设计要点
- 唯一数据入口，训练与推理都从这里取，避免多份口径。
- 官方标注是**稀疏**的（ADL 有帧缺行），缺失记为 LABEL_UNANNOTATED，绝不猜。
- 关键点缺失（kp[i] is None）记为 NaN + mask=False，不当成真实坐标。
"""
import csv
import io
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .. import config as C


@dataclass
class Sequence:
    name: str
    fps: float
    width: int
    height: int
    kp: np.ndarray          # (T, 33, 2) float32，无效点为 NaN
    vis: np.ndarray         # (T, 33) float32，缺失为 0
    frame_ok: np.ndarray    # (T,) bool，该帧是否检出姿态
    labels: np.ndarray      # (T,) int8，-1/0/1，缺标注为 -2
    seq_class: str          # 'fall' / 'adl'
    fold: int

    @property
    def n_frames(self):
        return self.kp.shape[0]

    @property
    def duration(self):
        return self.n_frames / self.fps

    def summary(self):
        lab = self.labels
        return {
            "name": self.name, "class": self.seq_class, "fold": self.fold,
            "fps": self.fps, "frames": self.n_frames,
            "pose_frames": int(self.frame_ok.sum()),
            "pose_missing": int((~self.frame_ok).sum()),
            "n_normal": int((lab == C.LABEL_NORMAL).sum()),
            "n_transition": int((lab == C.LABEL_TRANSITION).sum()),
            "n_lying": int((lab == C.LABEL_LYING).sum()),
            "n_unannotated": int((lab == C.LABEL_UNANNOTATED).sum()),
        }


@lru_cache(maxsize=1)
def _raw_labels():
    """返回 {序列名: {0-based 帧号: 标签}}，由官方 CSV 解析一次后缓存。"""
    out = {}
    for path in (C.FALL_CSV, C.ADL_CSV):
        if not os.path.exists(path):
            raise FileNotFoundError("找不到官方标注: %s" % path)
        with io.open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                seq, frame, label = row[0] + "-cam0", int(row[1]), int(row[2])
                out.setdefault(seq, {})[frame - 1] = label   # 官方帧号从 1 开始
    return out


@lru_cache(maxsize=1)
def _fold_map():
    """从逐帧特征表读 序列名 → 折号（该表已按序列分折，实测无跨折）。"""
    if not os.path.exists(C.FRAMES_CSV):
        raise FileNotFoundError("找不到逐帧特征表: %s" % C.FRAMES_CSV)
    folds = {}
    with io.open(C.FRAMES_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            seq, fold = row["序列名"], int(row["交叉验证折号"])
            if seq in folds and folds[seq] != fold:
                raise ValueError("序列 %s 跨多个折，分组已失效" % seq)
            folds[seq] = fold
    return folds


def list_sequences():
    return sorted(f[:-5] for f in os.listdir(C.KP_DIR) if f.endswith(".json"))


def load_sequence(name):
    path = os.path.join(C.KP_DIR, name + ".json")
    with io.open(path, encoding="utf-8") as f:
        d = json.load(f)

    n = int(d["n"])
    kp = np.full((n, 33, 2), np.nan, dtype=np.float32)
    vis = np.zeros((n, 33), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)

    for i, frame in enumerate(d["kp"][:n]):
        if not frame:
            continue
        for j, p in enumerate(frame):
            vis[i, j] = float(p.get("v", 0.0))
            if np.isfinite(p.get("x", np.nan)) and np.isfinite(p.get("y", np.nan)):
                kp[i, j, 0] = float(p["x"])
                kp[i, j, 1] = float(p["y"])
        ok[i] = bool(np.isfinite(kp[i, :, 0]).any())

    labels = np.full(n, C.LABEL_UNANNOTATED, dtype=np.int8)
    for frame0, lab in _raw_labels().get(name, {}).items():
        if 0 <= frame0 < n:
            labels[frame0] = lab

    folds = _fold_map()
    if name not in folds:
        raise KeyError("逐帧特征表里没有序列 %s，无法确定折号" % name)

    return Sequence(
        name=name, fps=float(d["fps"]), width=int(d["w"]), height=int(d["h"]),
        kp=kp, vis=vis, frame_ok=ok, labels=labels,
        seq_class="fall" if name.startswith("fall-") else "adl",
        fold=folds[name],
    )


def load_all():
    return [load_sequence(s) for s in list_sequences()]


def sequence_label_table(seqs):
    """逐帧三类标签（供窗口打标用）。返回 (T,) int8，-1 表示该帧不可用于监督。

    三类推导（见 docs/p0_audit.md 第三节）：
        normal            : 标签 -1（任何序列）
        fall              : fall 序列 且 标签 ∈ {0,1}
        intentional_lying : adl  序列 且 标签 = 1
    不可用：无标注（-2）、以及 adl 序列的 0 段（含「起身」，语义不纯）
    """
    out = []
    for s in seqs:
        lab = np.full(s.n_frames, -1, dtype=np.int8)
        fall_seq = s.seq_class == "fall"
        for i in range(s.n_frames):
            raw = s.labels[i]
            if raw == C.LABEL_UNANNOTATED:
                continue
            if raw == C.LABEL_NORMAL:
                lab[i] = C.CLASS_TO_ID["normal"]
            elif fall_seq:
                lab[i] = C.CLASS_TO_ID["fall"]
            elif raw == C.LABEL_LYING:
                lab[i] = C.CLASS_TO_ID["intentional_lying"]
            # adl + 0 → 保持 -1（模糊转移，不参与训练）
        out.append(lab)
    return out
