# -*- coding: utf-8 -*-
"""深度模型的视频推理：一次提特征、批量前向、按秒合并事件。

与训练严格对齐的三件事
--------------------
1. 姿态提取走 `dl/data/pose_extract.py`（conf 0.3 + pose_scale_for 放大），
   **不用** `dl/predict.py` 里那份 conf 0.5、不放大、也不带缩放的旧实现。
2. 特征走 `dl/data/features.flat_tensor(seq, mode)`，维度由特征层决定（rich=235）。
3. 建窗按**秒**：`W = round(win × fps)`，25fps 与 30fps 的时间跨度一致。

性能：整段视频只算一次特征张量，再从张量按窗口切片、整批前向；
不会「每取一个窗口重算一遍整段序列」。

因果性：窗口 = [end-W+1, end]，模型每个时刻只看到 ≤ 它的输入；
本模块做的是**整段视频离线分析**（先抽完关键点再滑窗），
不是摄像头实时流式处理，对外说明时不要混淆。
"""
import os
import time

import numpy as np

from . import config as C
from . import registry as R
from .data import features, pose_extract

THR_DEFAULT = 0.5        # 报警阈值：argmax==fall 且 p_fall ≥ thr
GAP_SEC_DEFAULT = 0.5    # 相邻跌倒窗口间隔 ≤ 该秒数，视为同一事件


def feature_matrix(seq, mode="rich"):
    """整段视频的 (T, F) 特征，只算一次。返回 (X, mask_cols)。"""
    return features.flat_tensor(seq, mode)


def window_index(n_frames, fps, win_sec, stride_sec):
    """按秒建窗，返回 [(start, end)]，end 含。不足一个窗口返回空表。"""
    W = max(2, int(round(win_sec * fps)))
    S = max(1, int(round(stride_sec * fps)))
    if n_frames < W:
        return [], W, S
    return [(e - W + 1, e) for e in range(W - 1, n_frames, S)], W, S


def stack_windows(X, idx):
    """从整段特征张量切出 (N, T, F)，避免重复计算。"""
    return np.stack([X[a:b + 1] for a, b in idx]).astype(np.float32)


def merge_events(probs, ends, fps, thr=THR_DEFAULT, gap_sec=GAP_SEC_DEFAULT):
    """连续的跌倒窗口合并成事件。间隔按**秒**换算成帧，保证 25/30fps 同义。"""
    gap = max(1, int(round(gap_sec * fps)))
    fall_id = C.CLASS_TO_ID["fall"]
    groups, cur = [], []
    for i, (p, e) in enumerate(zip(probs, ends)):
        hit = int(np.argmax(p)) == fall_id and float(p[fall_id]) >= thr
        if hit:
            if cur and (e - ends[cur[-1]]) > gap:
                groups.append(cur)
                cur = []
            cur.append(i)
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    ev = []
    for g in groups:
        e0, e1 = ends[g[0]], ends[g[-1]]
        ev.append({"t_start": round(e0 / fps, 3), "t_end": round(e1 / fps, 3),
                   "peak_prob": round(max(float(probs[i][fall_id]) for i in g), 4),
                   "n_windows": len(g)})
    return ev


def infer_sequence(seq, ensemble, thr=THR_DEFAULT, gap_sec=GAP_SEC_DEFAULT,
                   want_windows=True):
    """对一个 Sequence 做五折集成推理。

    返回 dict：
        model / win / stride / n_windows / thr
        probs (N,3) 均值、std (N,3) 折间分歧、ends、times
        events（时间区间）
        pose_rate（整段姿态检出率，低时结论不可靠）
        ms_per_window
    """
    t0 = time.time()
    mode = ensemble.mode
    X = features.flat_tensor(seq, mode)              # 只算一次
    idx, W, S = window_index(seq.n_frames, seq.fps, ensemble.win, ensemble.stride)
    if not idx:
        return {"model": ensemble.name, "win": ensemble.win, "stride": ensemble.stride,
                "n_windows": 0, "probs": [], "std": [], "ends": [], "times": [],
                "events": [], "pose_rate": float(seq.frame_ok.mean()) if seq.n_frames else 0.0,
                "ms_per_window": 0.0,
                "note": "视频短于一个窗口（%.2fs），无法推理" % ensemble.win,
                "feature_dim": int(X.shape[1]), "window_frames": W}

    Xw = stack_windows(X, idx)
    t1 = time.time()
    probs, std = ensemble.predict(Xw)
    infer_ms = (time.time() - t1) / max(1, len(idx)) * 1000

    ends = [b for _, b in idx]
    # 每个窗口的姿态覆盖率：低于 50% 时该窗口的预测不可靠，必须报出来
    cov = [float(seq.frame_ok[a:b + 1].mean()) for a, b in idx]
    events = merge_events(probs, ends, seq.fps, thr=thr, gap_sec=gap_sec)

    out = {
        "model": ensemble.name,
        "win": ensemble.win, "stride": ensemble.stride,
        "window_frames": W, "n_windows": len(idx),
        "thr": thr, "gap_sec": gap_sec,
        "feature_dim": int(X.shape[1]),
        "probs": [[round(float(v), 5) for v in p] for p in probs],
        "std": [[round(float(v), 5) for v in s] for s in std],
        "ends": [int(e) for e in ends],
        "times": [round(e / seq.fps, 3) for e in ends],
        "pose_cov": [round(c, 3) for c in cov],
        "events": events,
        "pose_rate": round(float(seq.frame_ok.mean()), 4) if seq.n_frames else 0.0,
        "ms_per_window": round(infer_ms, 3),
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }
    low = [i for i, c in enumerate(cov) if c < 0.5]
    if low:
        out["warn"] = ("%d/%d 个窗口姿态覆盖率 <50%%，这些窗口的预测不可靠"
                       % (len(low), len(idx)))
    # 可信度：低姿态覆盖率下模型仍会输出概率（softmax 总能给出一个分布），
    # 但那个分布没有语义——必须显式标成「不可信」，页面据此不展示概率。
    out["trusted"] = bool(out["pose_rate"] >= 0.5)
    if not out["trusted"]:
        out["warn_pose"] = ("整段姿态检出率仅 %.0f%%，深度模型输入严重不足，"
                            "结论应视为无效而非「未检测到」" % (100 * out["pose_rate"]))
        out["trust_reason"] = ("姿态检出率 %.1f%% < 50%%：关键点大面积缺失，"
                               "概率不作结论" % (100 * out["pose_rate"]))
    return out


def infer_video(path, model="tcn", kp_cache=None, thr=THR_DEFAULT, registry=None):
    """视频 → 关键点 → 特征 → 集成推理。返回推理结果 + 提取耗时。"""
    t0 = time.time()
    reg = registry or R.REGISTRY
    ens = reg.load(model)                       # 不可用会抛 RuntimeError
    seq = pose_extract.extract(path, cache_json=kp_cache)
    ext_ms = (time.time() - t0) * 1000
    res = infer_sequence(seq, ens, thr=thr)
    res["extract_ms"] = round(ext_ms, 1)
    res["fps"] = round(seq.fps, 3)
    res["frames"] = seq.n_frames
    res["duration"] = round(seq.duration, 3)
    return res
