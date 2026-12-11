# -*- coding: utf-8 -*-
"""生成 feature_schema.json：把「原始骨架 / 模型输入 / Excel 展示特征」三层关系固化。

为什么要有这个文件
------------------
Excel 是 26 列逐帧汇总，深度模型输入是 235 维逐点张量，两套表达**不是同一个东西**。
评审看到「26 ≠ 235」很容易误判为 bug，看到 26 列里标着「入模=是」又会误以为模型吃了这些列。
本文件由代码直接从 `dl/data/features.py` 与 `dl/acceptance.METRIC_DOC` 导出，
保证「文档怎么写」与「代码怎么算」不会脱节。

用法::

    python -m dl.build_feature_schema                 # 写到项目根目录
    python -m dl.build_feature_schema --out docs/x.json
"""
import argparse
import io
import json
import os
import sys
import time

from . import config as C
from .data import features

# MediaPipe Pose 33 点标准顺序（索引即张量最后一维的顺序，不可改）
POSE33 = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]

CHANNEL_DESC = {
    "x": ("画面归一化 x 坐标", "归一化(0~1)", "直接取 MediaPipe 输出，缺失为 NaN"),
    "y": ("画面归一化 y 坐标", "归一化(0~1)", "直接取 MediaPipe 输出，缺失为 NaN"),
    "vis": ("关键点可见度", "0~1", "低于 0.3 视为无效（与 dump_kp.py 一致）"),
    "vx": ("x 一阶差分 × fps", "归一化/秒", "因果：只用 t 与 t-1"),
    "vy": ("y 一阶差分 × fps", "归一化/秒", "因果：只用 t 与 t-1"),
    "nx": ("相对髋中心的 x / 躯干长", "无量纲", "跨尺度一致；髋缺失时退化到有效点均值"),
    "ny": ("相对髋中心的 y / 躯干长", "无量纲", "同上"),
    "ax": ("x 二阶差分 × fps²", "归一化/秒²", "仅 full 模式启用，本模型未用"),
    "ay": ("y 二阶差分 × fps²", "归一化/秒²", "仅 full 模式启用，本模型未用"),
    "speed": ("逐帧速度模长", "归一化/秒", "仅 full 模式启用，本模型未用"),
}

GLOBAL_DESC = [
    ("hip_y", "髋中心 y 坐标", "归一化(0~1)", "整体下坠信息，避免只给相对坐标时被抹掉"),
    ("torso_len", "躯干长（肩中点→髋中点）", "归一化", "尺度归一化基准；缺失退化为有效点包围盒高度"),
    ("n_valid", "有效关键点数", "个(0~33)", "可见度>0.3 且坐标有限的点数"),
    ("vis_mean", "平均可见度", "0~1", "33 点 visibility 均值，反映整体检出质量"),
]


def build(mode="rich", win=1.0, stride=0.25):
    names = features.channel_names(mode)
    per_point = len(features.CHANNELS[mode])
    n_global = 4
    dim = per_point * 33 + n_global
    assert dim == len(names), "通道名与维度不一致: %d vs %d" % (dim, len(names))

    # ---- 模型输入 ----
    chans = []
    for ci, cname in enumerate(features.CHANNELS[mode]):
        zh, unit, note = CHANNEL_DESC[cname]
        chans.append({
            "index": ci, "channel": cname, "name_zh": zh, "unit": unit,
            "note": note,
            "layout": "第 %d~%d 维 = %s@0 … %s@32（点序见 pose33）"
                      % (ci * 33, ci * 33 + 32, cname, cname),
        })

    model_input = {
        "dim": dim,
        "formula": "%d 通道 × 33 点 + %d 全局量 = %d" % (per_point, n_global, dim),
        "mode": mode,
        "channels": chans,
        "layout": "展平顺序：c0@0..c0@32, c1@0..c1@32, …, 最后 4 维为全局量",
        "pose33": [{"index": i, "name": n} for i, n in enumerate(POSE33)],
        "globals": [{"index": per_point * 33 + i, "name": g[0], "name_zh": g[1],
                     "unit": g[2], "note": g[3]} for i, g in enumerate(GLOBAL_DESC)],
        "normalization": {
            "method": "逐维标准化 (x - mu) / sd",
            "mu_sd_source": "只用训练折（按原始视频分组）统计，存在 fold{k}_norm.npz",
            "nan_policy": "标准化后 NaN→0，并由有效掩码告知模型该点缺失",
            "leakage_guard": "测试折的统计量从不参与 mu/sd 计算",
        },
        "window": {
            "length_sec": win, "stride_sec": stride,
            "frame_rule": "W = round(win × fps)，按**秒**而不是按固定帧数",
            "fps_note": "25fps → W=25（1.0s）；30fps → W=30（1.0s）；两者时间跨度相同",
            "causality": "窗口 = [t-W+1, t]，不含任何未来帧；标签取窗末帧",
            "label_policy": "窗末帧标签为 -2（无标注）时丢弃该窗口",
        },
        "classes": {"0": "normal", "1": "fall", "2": "intentional_lying"},
    }

    # ---- Excel 展示特征 ----
    from . import acceptance as A
    display = []
    for d in A.METRIC_DOC:
        col, zh, unit, definition, example, in_model, note = d
        in_rule = col in ("aspect_pose", "aspect_fg", "fg_area_frac", "hip_y",
                          "torso_angle_deg", "energy")
        display.append({
            "column": col, "name_zh": zh, "unit": unit,
            "definition": definition, "example": example,
            "in_model": in_model, "in_model_note": note,
            "in_rule": in_rule,
            "role": ("元信息" if in_model == "否" and note.startswith("元信息")
                     else "规则判定" if in_rule
                     else "监督目标" if col == "label_class3"
                     else "展示指标"),
        })

    # ---- 一致性核对：谁真的进了模型 ----
    direct = [d["column"] for d in display if d["in_model"] == "是"]
    indirect = [d["column"] for d in display if d["in_model"] == "间接"]
    used = [d["column"] for d in display if d["in_model"] in ("是", "间接")]

    return {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project": "fall-detection",
        "purpose": "区分「原始骨架 / 神经网络输入 / Excel 展示特征」三层，避免把 26 列当成模型输入",
        "raw_skeleton": {
            "source": "MediaPipe Pose (model_complexity=1, min_detection_confidence=0.3)",
            "points": 33, "channels_per_point": ["x", "y", "visibility"],
            "raw_shape": "(T, 33, 3)",
            "visibility_threshold": C.VIS_OK,
        },
        "model_input": model_input,
        "display_features": {
            "file": "acceptance/frames_acceptance.csv",
            "columns": len(display),
            "rows": 1841,
            "items": display,
            "legend": {
                "是": "该列值本身进入模型（全局量）",
                "间接": "模型用同源关键点/派生量，不是这一列原值",
                "否": "仅展示、规则判定或标签溯源",
            },
            "columns_in_model_direct": direct,
            "columns_in_model_indirect": indirect,
        },
        "consistency_check": {
            "model_dim": dim,
            "display_columns": len(display),
            "overlap_direct": len(direct),
            "overlap_any": len(used),
            "statement": "235 维与 26 列是两套表达：26 列是逐帧汇总，"
                         "235 维是逐点张量展开。仅 %d 列以原值进入模型，%d 列同源。"
                         % (len(direct), len(used)),
        },
        "channel_names_sample": names[:8] + ["..."] + names[-4:],
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.PKG, "feature_schema.json"))
    ap.add_argument("--win", type=float, default=1.0)
    ap.add_argument("--stride", type=float, default=0.25)
    args = ap.parse_args()

    schema = build(win=args.win, stride=args.stride)
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)

    mi = schema["model_input"]
    dc = schema["display_features"]
    print("模型输入 %d 维（%s 模式）" % (mi["dim"], mi["mode"]))
    print("Excel 展示 %d 列：直接入模 %d 列、间接同源 %d 列"
          % (dc["columns"], len(dc["columns_in_model_direct"]),
             len(dc["columns_in_model_indirect"])))
    print("已写 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
