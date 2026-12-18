# -*- coding: utf-8 -*-
"""统一评价口径。所有模型都用这里的函数，避免各自算一套。

指标：Accuracy / Macro-F1 / 各类 P·R·F1 / 混淆矩阵 /
      按序列聚类的 Bootstrap 95% CI / 序列级检出与误报 / FA per hour / 报警延迟。
"""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from . import config as C

NAMES = C.CLASS_NAMES


def classification_metrics(y_true, y_pred, n_classes=3):
    labels = list(range(n_classes))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                 "f1": float(f[i]), "support": int(s[i])}
                      for i in range(n_classes)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "fall_f1": float(f[NAMES.index("fall")]),
        "fall_recall": float(r[NAMES.index("fall")]),
        "fall_precision": float(p[NAMES.index("fall")]),
        "lying_false_fall_rate": _lying_false_fall(y_true, y_pred),
    }


def _lying_false_fall(y_true, y_pred):
    """主动躺下被判成跌倒的比例（最不能忍的错误）。"""
    m = np.asarray(y_true) == NAMES.index("intentional_lying")
    if not m.any():
        return float("nan")
    return float((np.asarray(y_pred)[m] == NAMES.index("fall")).mean())


def bootstrap_ci(y_true, y_pred, groups, n_boot=1000, seed=0, alpha=0.05):
    """按序列（groups）整体重采样，避免同序列窗口被拆到两边导致区间偏窄。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        stats.append(f1_score(y_true[idx], y_pred[idx], labels=[0, 1, 2],
                              average="macro", zero_division=0))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def predicted_events(windows, probs, thr=0.5):
    """把连续的「跌倒」窗口合并成事件：同一序列内预测为 fall 且概率 ≥ thr 的窗口连成一段。"""
    by_seq = {}
    for w, pr in zip(windows, probs):
        if int(np.argmax(pr)) == NAMES.index("fall") and float(pr[NAMES.index("fall")]) >= thr:
            by_seq.setdefault(w.seq, []).append(w.end)

    events = {}
    for seq, ends in by_seq.items():
        ends = sorted(ends)
        grp = [ends[0]]
        for e in ends[1:]:
            if e - grp[-1] <= 15:          # 0.5s @30fps：同一事件的相邻窗口
                grp.append(e)
            else:
                events.setdefault(seq, []).append(grp)
                grp = [e]
        events.setdefault(seq, []).append(grp)
    return events


def event_level(seqs, windows, probs, thr=0.5):
    """序列级：跌倒序列检出率、ADL 误报与 fall_extra 拆列、FA/h、报警延迟。

    口径统一：
    - 跌倒分母固定为 seqs 中的全部跌倒序列（切不出窗口的序列计为漏检，不从分母剔除）；
    - 误报拆为「adl_false_events（ADL 序列上的全部事件）」与
      「fall_extra_events（跌倒序列上落在 [onset-1s, onset+2s] 之外的额外事件）」两列，
      总误报 total_false_events = adl_false_events + fall_extra_events，与规则系统同口径；
    - false_events 保持兼容为 adl_false_events。
    """
    ev = predicted_events(windows, probs, thr)
    fall_seq = [s for s in seqs if s.seq_class == "fall"]
    adl_seq = [s for s in seqs if s.seq_class == "adl"]

    detected, latencies, fall_extra = 0, [], 0
    for s in fall_seq:
        # 官方跌倒起点：首个 0 标签帧
        onset = np.where(s.labels == C.LABEL_TRANSITION)[0]
        if not len(onset):
            fall_extra += len(ev.get(s.name, []))
            continue
        t_on = onset[0] / s.fps
        hit = None
        for grp in ev.get(s.name, []):
            grp_hit = None
            for e in grp:
                t = e / s.fps
                if t_on - 1.0 <= t <= t_on + 2.0:
                    grp_hit = t
                    break
            if grp_hit is not None:
                if hit is None:
                    hit = grp_hit
            else:
                fall_extra += 1
        if hit is not None:
            detected += 1
            latencies.append(hit - t_on)

    adl_false_events = sum(len(ev.get(s.name, [])) for s in adl_seq)
    adl_false_seqs = sum(1 for s in adl_seq if ev.get(s.name))
    hours = sum(s.n_frames / s.fps for s in adl_seq) / 3600.0

    return {
        "fall_sequences": len(fall_seq),
        "detected": detected,
        "detection_rate": detected / max(1, len(fall_seq)),
        "adl_sequences": len(adl_seq),
        "adl_false_seqs": adl_false_seqs,
        "false_events": adl_false_events,
        "adl_false_events": adl_false_events,
        "fall_extra_events": fall_extra,
        "total_false_events": adl_false_events + fall_extra,
        "adl_hours": round(hours, 4),
        "false_alarms_per_hour": round(adl_false_events / hours, 2) if hours > 0 else float("nan"),
        "median_latency_s": round(float(np.median(latencies)), 3) if latencies else float("nan"),
    }
