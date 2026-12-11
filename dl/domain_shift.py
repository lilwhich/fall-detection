# -*- coding: utf-8 -*-
"""跨机位域偏移分析：URFD（俯拍远景 320×240）vs 课内近景（640×480）。

产出两类证据：
    1. 物理量对比（人体框尺度、可见度、缺失率、质心位移、速度）——可解释、可交底
    2. 235 维特征的标准化均值差（SMD）排序——定位「哪些特征变了」

SMD = (mu_target - mu_source) / sqrt((sd_src^2 + sd_tgt^2) / 2)
|SMD| < 0.2 视为轻微差异，> 0.8 视为严重偏移（与流行病学常用经验阈值一致）。

用法::

    python -m dl.domain_shift --out <目录>
"""
import argparse
import io
import json
import os
import sys

import numpy as np

from . import config as C
from .data import features, pose_extract, pose_source

VIDEOS = [("1", os.path.join("videos", "1.mp4")),
          ("2", os.path.join("videos", "2.mp4"))]


def seq_stats(seq, tag):
    """单序列的物理量统计。"""
    mask = features.valid_mask(seq)
    scale = features.torso_scale(seq, mask)
    hip = features.hip_center(seq, mask)
    ok = seq.frame_ok

    torso_norm = float(np.nanmedian(scale)) if np.isfinite(scale).any() else np.nan
    # 归一化坐标以画面宽度为基准，换算成像素才是「人体在画面里多大」
    torso_px = torso_norm * seq.width if seq.width else np.nan
    n_valid = mask.sum(axis=1)

    # 质心下沉：整段内髋部 y 的极差（归一化），以及每秒变化率
    hy = hip[:, 1]
    hip_range = float(np.nanmax(hy) - np.nanmin(hy)) if np.isfinite(hy).any() else np.nan

    # 速度：features 里的 vx/vy 已换算成「每秒」归一化坐标变化量
    arr, mask2 = features.node_tensor(seq, "rich")
    vy = arr[:, 4, :]                    # rich 通道顺序 x,y,vis,vx,vy,nx,ny
    speed = np.abs(vy[np.isfinite(vy)])

    return {
        "seq": tag,
        "dataset": "course-near" if tag.startswith("video") else (
            "urfd-fall" if seq.seq_class == "fall" else "urfd-adl"),
        "fps": seq.fps, "frames": seq.n_frames, "duration": round(seq.duration, 2),
        "pose_rate": round(float(ok.mean()), 3),
        "miss_rate": round(1.0 - float(ok.mean()), 3),
        "n_valid_median": float(np.median(n_valid)),
        "vis_mean": round(float(seq.vis.mean()), 4),
        "torso_len_norm": round(torso_norm, 4) if np.isfinite(torso_norm) else None,
        "torso_len_px": round(torso_px, 1) if np.isfinite(torso_px) else None,
        "hip_y_range": round(hip_range, 4) if np.isfinite(hip_range) else None,
        "speed_median": round(float(np.median(speed)), 4) if speed.size else None,
        "speed_p95": round(float(np.percentile(speed, 95)), 4) if speed.size else None,
    }


def frame_features(seq):
    """(T, 235) 逐帧特征；NaN 保留，后续按列统计。"""
    return features.flat_tensor(seq, "rich")


def smd_table(src_frames, tgt_frames, names):
    """按列算 SMD。src/tgt 为已拼接的 (N, F) 矩阵。"""
    out = []
    for j, nm in enumerate(names):
        a = src_frames[:, j]
        b = tgt_frames[:, j]
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        if a.size < 10 or b.size < 10:
            continue
        ma, mb = float(a.mean()), float(b.mean())
        sa, sb = float(a.std()), float(b.std())
        den = np.sqrt((sa ** 2 + sb ** 2) / 2.0)
        smd = (mb - ma) / den if den > 1e-9 else 0.0
        out.append({"feature": nm, "mu_urfd": round(ma, 5), "mu_course": round(mb, 5),
                    "sd_urfd": round(sa, 5), "sd_course": round(sb, 5),
                    "smd": round(float(smd), 3),
                    "ratio": round(mb / ma, 3) if abs(ma) > 1e-9 else None,
                    "n_urfd": int(a.size), "n_course": int(b.size)})
    out.sort(key=lambda d: -abs(d["smd"]))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.OUT_DIR, "cross_camera"))
    ap.add_argument("--video-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("加载 URFD 70 段 ...")
    urfd = pose_source.load_all()

    rows, urfd_frames = [], []
    for s in urfd:
        rows.append(seq_stats(s, s.name))
        urfd_frames.append(frame_features(s))
    src = np.concatenate(urfd_frames, axis=0)
    print("URFD 逐帧特征 %s" % (src.shape,))

    course_frames, course_rows = [], []
    for vid, rel in VIDEOS:
        p = os.path.join(args.video_dir, rel)
        if not os.path.exists(p):
            print("[跳过] %s" % p)
            continue
        seq = pose_extract.extract(p, name="video" + vid,
                                   cache_json=os.path.join(args.out, "kp_%s.json" % vid))
        st = seq_stats(seq, "video" + vid)
        course_rows.append(st)
        course_frames.append(frame_features(seq))
        print("%s: 姿态率 %.0f%% | 躯干长 %.0f px | 可见度 %.3f | 有效点中位 %.0f"
              % (seq.name, 100 * st["pose_rate"], st["torso_len_px"] or -1,
                 st["vis_mean"], st["n_valid_median"]))

    tgt = np.concatenate(course_frames, axis=0)
    names = features.channel_names("rich")
    smds = smd_table(src, tgt, names)

    # 分数据集汇总
    def agg(ds):
        sel = [r for r in rows if r["dataset"] == ds]
        if not sel:
            return None
        return {
            "n": len(sel),
            "pose_rate": round(float(np.mean([r["pose_rate"] for r in sel])), 3),
            "vis_mean": round(float(np.mean([r["vis_mean"] for r in sel])), 4),
            "n_valid_median": float(np.median([r["n_valid_median"] for r in sel])),
            "torso_len_px_median": float(np.median([r["torso_len_px"] for r in sel
                                                    if r["torso_len_px"]])),
            "speed_median": round(float(np.median([r["speed_median"] for r in sel])), 4),
        }

    summary = {
        "urfd_fall": agg("urfd-fall"),
        "urfd_adl": agg("urfd-adl"),
        "course": {
            "n": len(course_rows),
            "pose_rate": round(float(np.mean([r["pose_rate"] for r in course_rows])), 3),
            "vis_mean": round(float(np.mean([r["vis_mean"] for r in course_rows])), 4),
            "n_valid_median": float(np.median([r["n_valid_median"] for r in course_rows])),
            "torso_len_px_median": float(np.median([r["torso_len_px"] for r in course_rows])),
            "speed_median": round(float(np.median([r["speed_median"] for r in course_rows])), 4),
        },
        "per_sequence": rows + course_rows,
        "smd_top": smds[:40],
        "smd_counts": {
            "n_features": len(smds),
            "abs_gt_0.8": sum(1 for d in smds if abs(d["smd"]) > 0.8),
            "abs_gt_1.5": sum(1 for d in smds if abs(d["smd"]) > 1.5),
            "abs_lt_0.2": sum(1 for d in smds if abs(d["smd"]) < 0.2),
        },
    }

    with io.open(os.path.join(args.out, "domain_shift.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 全量 SMD 也落一份 CSV
    import csv
    with io.open(os.path.join(args.out, "domain_shift_smd.csv"), "w",
                 encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(smds[0].keys()))
        w.writeheader()
        w.writerows(smds)

    print("\n=== 数据集对比 ===")
    for k in ("urfd_fall", "urfd_adl", "course"):
        a = summary[k]
        if a:
            print("%-10s n=%2d 姿态率 %.0f%% 可见度 %.3f 有效点 %.0f 躯干 %.0f px 速度中位 %.4f"
                  % (k, a["n"], 100 * a["pose_rate"], a["vis_mean"],
                     a["n_valid_median"], a["torso_len_px_median"], a["speed_median"]))

    print("\n=== 偏移最大的 12 个特征 ===")
    for d in smds[:12]:
        print("  %-14s SMD %+.2f  URFD %.4g -> 课内 %.4g" %
              (d["feature"], d["smd"], d["mu_urfd"], d["mu_course"]))
    c = summary["smd_counts"]
    print("\n|SMD|>0.8 的特征 %d / %d，>1.5 的 %d，<0.2 的 %d"
          % (c["abs_gt_0.8"], c["n_features"], c["abs_gt_1.5"], c["abs_lt_0.2"]))
    print("\n已写出 domain_shift.json / domain_shift_smd.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
