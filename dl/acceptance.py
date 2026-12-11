# -*- coding: utf-8 -*-
"""验收交付：10 段视频逐帧指标提取。

设计原则
- 逐帧按**原始 FPS** 读取，时间戳 = 帧序号 / fps，不重采样、不插值
- 指标与生产判定链同源：帧差能量用 `fall_detect.motion_energy`，
  前景框用 `fall_detect.run_route_b`（MOG2 参数与生产一致），
  姿态用训练同一份关键点缓存（MediaPipe Pose，complexity=1，conf=0.3，2 倍放大）
- **真实标签只来自官方逐帧 CSV**（-1 跌倒前 / 0 倒地过程 / 1 倒地后），
  绝不用模型预测代替；无标注帧显式记 -2 与「无标注」，不猜

用法::

    python -m dl.acceptance                  # 提取 + 写 CSV
    python -m dl.acceptance --only V01       # 只跑一段（调试）
"""
import argparse
import csv
import io
import json
import os
import sys

import numpy as np

from . import config as C
from .data import features, pose_extract, pose_source

# ---------------------------------------------------------------- 视频清单
# 选择标准（写进交付文档，避免被质疑「挑好看的」）：
#   1. 5 折 × (1 段跌倒 + 1 段 ADL)，保证每折的验证集同时含跌倒与日常活动
#   2. 姿态覆盖率 ≥ 97%，标注完整（都有 -1/0/1 三段），便于演示与教学
#   3. ADL 段都含「主动躺下」帧，保证三分类里的 intentional_lying 有样本
# 这 10 段是「可用性筛选」后的子集，不代表 URFD 全量难度；
# 全量 70 段的结论另见 docs/dl_results.md（检出 29/30、误报 16/40）。
ACCEPT = [
    ("V01", "fall-20-cam0", "URFD / cam0 RGB", "跌倒", 0),
    ("V02", "adl-35-cam0", "URFD / cam0 RGB", "日常活动（含主动躺下）", 0),
    ("V03", "fall-06-cam0", "URFD / cam0 RGB", "跌倒", 1),
    ("V04", "adl-31-cam0", "URFD / cam0 RGB", "日常活动（含主动躺下）", 1),
    ("V05", "fall-02-cam0", "URFD / cam0 RGB", "跌倒", 2),
    ("V06", "adl-32-cam0", "URFD / cam0 RGB", "日常活动（含主动躺下）", 2),
    ("V07", "fall-03-cam0", "URFD / cam0 RGB", "跌倒", 3),
    ("V08", "adl-33-cam0", "URFD / cam0 RGB", "日常活动（含主动躺下）", 3),
    ("V09", "fall-09-cam0", "URFD / cam0 RGB", "跌倒", 4),
    ("V10", "adl-34-cam0", "URFD / cam0 RGB", "日常活动（含主动躺下）", 4),
]

LABEL_ZH = {-1: "跌倒前/正常", 0: "倒地过程", 1: "倒地后/躺地", -2: "无标注"}
CLASS3 = {"normal": "正常", "fall": "跌倒", "intentional_lying": "主动躺下"}

# 逐帧特征列（顺序即 Excel 列序），doc 见 METRIC_DOC
#
# METRIC_DOC 第 6 列「是否入模」只用三种取值，且必须与 feature_schema.json 一致：
#   是    → 该列的值本身就是 235 维模型输入的一项（全局量）
#   间接  → 模型用的是同源关键点/派生量，但不是这一列的原值
#   否    → 只用于展示、规则判定或标签溯源，不进入神经网络
# 第 7 列写明它在模型输入里的去向，供评审逐个核对。
FRAME_COLS = [
    "video_id", "seq", "fps", "frame_idx", "t_sec",
    "label_raw", "label_zh", "label_class3", "label_source",
    "pose_ok", "aspect_pose", "aspect_fg", "fg_area_frac",
    "hip_x", "hip_y", "sho_x", "sho_y", "torso_angle_deg", "torso_len_px",
    "center_x", "center_y", "disp_px", "speed_norm_ps",
    "energy", "vis_mean", "n_valid",
]

METRIC_DOC = [
    ("video_id", "视频编号", "-", "交付用编号 V01~V10", "V01", "否", "元信息"),
    ("seq", "原始序列名", "-", "URFD 数据集中的文件名（不含扩展名）", "fall-20-cam0", "否", "元信息"),
    ("fps", "帧率", "fps", "OpenCV CAP_PROP_FPS 读取的原始帧率", "30.0", "否", "窗口按秒换算用"),
    ("frame_idx", "帧序号", "-", "从 0 开始，按原始帧序，不重采样", "0", "否", "元信息"),
    ("t_sec", "时间戳", "s", "frame_idx / fps", "0.000", "否", "元信息"),
    ("label_raw", "官方逐帧标签", "-",
     "URFD 官方 CSV：-1 跌倒前、0 倒地过程、1 倒地后；-2 表示该帧无标注（不猜）", "-1", "否",
     "标签溯源，不做输入"),
    ("label_zh", "标签中文含义", "-", "label_raw 的中文解释", "跌倒前/正常", "否", "展示"),
    ("label_class3", "三分类标签", "-",
     "训练用标签：-1→正常；跌倒段 0/1→跌倒；ADL 段 1→主动躺下；"
     "ADL 段 0 与无标注帧→不可用（不参与训练）", "正常", "否",
     "监督目标（训练的 y），不是模型输入"),
    ("label_source", "标签来源", "-", "官方逐帧标注 CSV 文件名，可追溯", "urfall-cam0-falls.csv",
     "否", "标签溯源"),
    ("pose_ok", "该帧是否检出姿态", "0/1", "MediaPipe Pose 该帧是否返回 33 点", "1", "间接",
     "决定 vis 通道与 n_valid 的取值"),
    ("aspect_pose", "人体宽高比（骨架）", "-",
     "可见度>0.3 的关键点包围盒 宽/高；>1.25 触发规则系统形态越界", "0.62", "否",
     "仅规则 A 路；模型无宽高比通道"),
    ("aspect_fg", "前景框宽高比", "-", "MOG2 最大前景连通域包围盒 宽/高", "0.71", "否",
     "仅规则 B 路；模型不用前景"),
    ("fg_area_frac", "前景面积占比", "-", "MOG2 最大前景框面积 / 画面面积", "0.0124", "否",
     "仅规则 B2 兜底；模型不用前景"),
    ("hip_x", "髋部中心 x", "归一化", "左右髋(23,24)中点，相对画面宽", "0.512", "间接",
     "作为 nx/ny 的归一化中心（不单独入模）"),
    ("hip_y", "髋部中心 y", "归一化", "左右髋(23,24)中点，相对画面高；下坠的关键观测量", "0.734",
     "是", "全局量 hip_y"),
    ("sho_x", "肩部中心 x", "归一化", "左右肩(11,12)中点", "0.508", "间接", "x@11、x@12"),
    ("sho_y", "肩部中心 y", "归一化", "左右肩(11,12)中点", "0.412", "间接", "y@11、y@12"),
    ("torso_angle_deg", "躯干倾角", "度",
     "肩→髋向量与竖直方向的夹角，0=直立，90=水平", "12.4", "否",
     "由肩髋派生；模型无角度通道"),
    ("torso_len_px", "躯干长度", "像素", "肩中点→髋中点距离 × 画面宽；反映人体在画面中的尺度",
     "53.1", "间接", "全局量 torso_len（归一化单位，非像素）"),
    ("center_x", "人体中心 x", "归一化", "可见度>0.3 关键点的 x 均值", "0.505", "否", "仅展示"),
    ("center_y", "人体中心 y", "归一化", "可见度>0.3 关键点的 y 均值", "0.601", "否",
     "下坠由全局量 hip_y 表达"),
    ("disp_px", "逐帧中心位移", "像素", "本帧与上一帧人体中心的欧氏距离；首帧为 0", "1.42", "否",
     "模型用逐点 vx/vy（每秒变化）"),
    ("speed_norm_ps", "归一化运动速度", "/秒", "逐帧中心位移（归一化） × fps", "0.043", "间接",
     "与 vx/vy 同源，speed 通道仅在 full 模式下启用"),
    ("energy", "帧差运动能量", "灰度级/帧",
     "320×240 灰度 → 5×5 高斯 → 与上一帧逐像素绝对差均值；首帧为 0", "0.183", "否",
     "仅规则 C 路能量门控"),
    ("vis_mean", "平均关键点可见度", "-", "33 点 visibility 的均值", "0.786", "是", "全局量 vis_mean"),
    ("n_valid", "有效关键点数", "个", "visibility>0.3 的关键点个数（满值 33）", "33", "是",
     "全局量 n_valid"),
]


def video_path(seq):
    return os.path.join(C.URFD, "rgb", seq + ".mp4")


def frame_rows(vid, seq_name, seq, energy, fg_rows, labels3, label_src):
    """逐帧组装。energy/fg_rows 由生产函数给出，长度与帧数一致。"""
    n = seq.n_frames
    mask = features.valid_mask(seq)
    hip = features.hip_center(seq, mask)
    sho = np.full((n, 2), np.nan, dtype=np.float32)
    for i in range(n):
        m = mask[i]
        if m[C.L_SHO] and m[C.R_SHO]:
            sho[i] = (seq.kp[i, C.L_SHO] + seq.kp[i, C.R_SHO]) / 2.0
        elif m.any():
            sho[i] = seq.kp[i, m].mean(axis=0)

    scale = features.torso_scale(seq, mask) * seq.width
    # 躯干倾角：与竖直方向夹角
    dy = hip[:, 1] - sho[:, 1]
    dx = hip[:, 0] - sho[:, 0]
    ang = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))

    center = np.full((n, 2), np.nan, dtype=np.float32)
    n_valid = mask.sum(axis=1)
    for i in range(n):
        if n_valid[i]:
            center[i] = seq.kp[i, mask[i]].mean(axis=0)

    disp = np.full(n, np.nan, dtype=np.float32)
    disp[0] = 0.0
    if n > 1:
        d = np.linalg.norm(np.diff(center, axis=0), axis=1)
        d = np.where(np.isfinite(d), d, np.nan)
        disp[1:] = d

    rows = []
    for i in range(n):
        raw = int(seq.labels[i])
        fg = fg_rows[i] if i < len(fg_rows) else {"aspect": np.nan, "box": None, "cy": np.nan}
        box = fg.get("box")
        area = (box[2] * box[3]) / float(seq.width * seq.height) if box else np.nan
        cls3 = int(labels3[i])
        rows.append({
            "video_id": vid, "seq": seq_name, "fps": round(seq.fps, 2),
            "frame_idx": i, "t_sec": round(i / seq.fps, 3),
            "label_raw": raw, "label_zh": LABEL_ZH.get(raw, "?"),
            "label_class3": (CLASS3[C.CLASS_NAMES[cls3]] if cls3 >= 0 else "不可用"),
            "label_source": label_src,
            "pose_ok": int(bool(seq.frame_ok[i])),
            "aspect_pose": _r(_bbox_aspect(seq, i)),
            "aspect_fg": _r(fg.get("aspect")),
            "fg_area_frac": _r(area),
            "hip_x": _r(hip[i, 0] if np.isfinite(hip[i, 0]) else np.nan),
            "hip_y": _r(hip[i, 1] if np.isfinite(hip[i, 1]) else np.nan),
            "sho_x": _r(sho[i, 0] if np.isfinite(sho[i, 0]) else np.nan),
            "sho_y": _r(sho[i, 1] if np.isfinite(sho[i, 1]) else np.nan),
            "torso_angle_deg": _r(ang[i]),
            "torso_len_px": _r(scale[i]),
            "center_x": _r(center[i, 0]),
            "center_y": _r(center[i, 1]),
            "disp_px": _r(disp[i] * seq.width),
            "speed_norm_ps": _r(disp[i] * seq.fps),
            "energy": round(float(energy[i]) if i < len(energy) else 0.0, 4),
            "vis_mean": round(float(seq.vis[i].mean()), 4),
            "n_valid": int(n_valid[i]),
        })
    return rows


def _bbox_aspect(seq, i):
    m = seq.vis[i] > C.VIS_OK
    m &= np.isfinite(seq.kp[i, :, 0])
    if m.sum() < 3:
        return np.nan
    x = seq.kp[i, m, 0]
    y = seq.kp[i, m, 1]
    w = float(x.max() - x.min())
    h = float(y.max() - y.min())
    return w / h if h > 1e-6 else np.nan


def _r(v, nd=4):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(v) else round(v, nd)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "acceptance"))
    ap.add_argument("--only", default=None, help="只跑某个 video_id，调试用")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import fall_detect as fd                     # 复用生产口径，不另写一套

    seqs = {s.name: s for s in pose_source.load_all()}
    labels3 = {s.name: pose_source.sequence_label_table([s])[0] for s in seqs.values()}

    all_rows, summary = [], []
    for vid, name, source, cls_zh, fold in ACCEPT:
        if args.only and vid != args.only:
            continue
        path = video_path(name)
        if not os.path.exists(path):
            print("[跳过] 缺视频 %s" % path)
            continue
        # URFD 段一律走 pose_source：它已把官方逐帧 CSV 合并进 labels，
        # 用通用提取器重建会把标签清成 -2（曾经的真 bug，勿改回）
        seq = pose_source.load_sequence(name)
        energy, fps_e = fd.motion_energy(path)
        fg_rows, fps_b, _ = fd.run_route_b(path)
        if len(energy) != seq.n_frames:
            raise ValueError("%s 帧数与能量序列不一致: %d vs %d"
                             % (name, seq.n_frames, len(energy)))
        lab_src = "urfall-cam0-falls.csv" if name.startswith("fall-") else "urfall-cam0-adls.csv"
        rows = frame_rows(vid, name, seq, energy, fg_rows, labels3[name], lab_src)
        all_rows += rows

        lab = seq.labels
        summary.append({
            "video_id": vid, "seq": name, "source": source, "class": cls_zh, "fold": fold,
            "fps": round(seq.fps, 2), "frames": seq.n_frames,
            "duration_s": round(seq.duration, 2),
            "width": seq.width, "height": seq.height,
            "pose_rate": round(float(seq.frame_ok.mean()), 3),
            "n_normal": int((lab == C.LABEL_NORMAL).sum()),
            "n_transition": int((lab == C.LABEL_TRANSITION).sum()),
            "n_lying": int((lab == C.LABEL_LYING).sum()),
            "n_unlabeled": int((lab == C.LABEL_UNANNOTATED).sum()),
            "n_class_fall": int(sum(1 for r in rows if r["label_class3"] == "跌倒")),
            "n_class_lying": int(sum(1 for r in rows if r["label_class3"] == "主动躺下")),
            "n_class_normal": int(sum(1 for r in rows if r["label_class3"] == "正常")),
            "n_class_unused": int(sum(1 for r in rows if r["label_class3"] == "不可用")),
            "energy_max": round(float(max(energy)) if energy else 0.0, 4),
            "aspect_pose_max": round(float(max([r["aspect_pose"] for r in rows
                                                if r["aspect_pose"] != ""] or [0])), 3),
            "label_file": lab_src,
            # 相对 URFD 根目录，便于换机器；不写本机绝对路径
            "path": os.path.relpath(path, C.URFD).replace("\\", "/"),
        })
        print("%s %-14s %-6s %3d 帧 %5.2fs 姿态 %.0f%% | 正常 %3d 跌倒 %3d 躺下 %3d 不可用 %3d | 能量峰 %.3f"
              % (vid, name, cls_zh[:4], seq.n_frames, seq.duration,
                 100 * seq.frame_ok.mean(),
                 summary[-1]["n_class_normal"], summary[-1]["n_class_fall"],
                 summary[-1]["n_class_lying"], summary[-1]["n_class_unused"],
                 summary[-1]["energy_max"]))

    # ---- 落盘 ----
    frames_csv = os.path.join(args.out, "frames_acceptance.csv")
    with io.open(frames_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FRAME_COLS)
        w.writeheader()
        w.writerows(all_rows)

    sum_csv = os.path.join(args.out, "videos_summary.csv")
    with io.open(sum_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["video_id"])
        w.writeheader()
        w.writerows(summary)

    manifest = {
        "generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "URFD (University of Rzeszów Fall Detection) cam0 RGB",
        "license": "CC BY-NC-SA 4.0",
        "selection_rule": "5 折 × (1 跌倒 + 1 ADL)；姿态覆盖率≥97%；ADL 均含主动躺下帧",
        "label_source": "官方逐帧 CSV（-1 跌倒前 / 0 倒地过程 / 1 倒地后）",
        "frames_total": len(all_rows),
        "videos": summary,
        "metric_doc": [dict(zip(["column", "name_zh", "unit", "definition", "example",
                                 "in_model", "in_model_note"], d))
                       for d in METRIC_DOC],
        # 明确写清：下面这 26 列**不是**神经网络输入，模型输入是 235 维骨架张量
        "metric_doc_legend": {
            "in_model": {"是": "该列值本身进入模型（全局量）",
                         "间接": "模型用同源关键点/派生量，但不是这一列原值",
                         "否": "仅展示、规则判定或标签溯源"},
            "model_input": "235 维 = rich 模式 7 通道 × 33 点 + 4 个全局量，"
                           "详见 feature_schema.json",
        },
    }
    with io.open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    with io.open(os.path.join(args.out, "seqs_accept10.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(name for _, name, _, _, _ in ACCEPT) + "\n")

    print("\n逐帧表 %d 行 × %d 列 -> %s" % (len(all_rows), len(FRAME_COLS), frames_csv))
    print("视频汇总 %d 段 -> %s" % (len(summary), sum_csv))
    print("清单与指标定义 -> manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
