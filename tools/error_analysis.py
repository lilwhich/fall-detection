# -*- coding: utf-8 -*-
"""逐事件错误分析：把每个误报 / 漏报摊开，并给出可核查的原因分类。

输出
----
- `output/error_analysis.csv`：逐事件明细（可用 Excel 打开）
- `docs/error_analysis.md`：按类别汇总 + 典型案例 + 方法局限

原则
----
机器只做**能由数据判定**的归类（官方标注在该时刻是否为躺地、姿态覆盖率、生效路线、
能量证据强度），**不能可靠判定的统一标 `待人工复核`**，不替人编解释。
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                    # noqa: E402

import fall_detect as fd                              # noqa: E402
import rule_ablation as A                             # noqa: E402

WIN_EARLY, WIN_LATE = A.WIN_EARLY, A.WIN_LATE
POSE_LOW = 0.5            # 事件前后 1s 的姿态覆盖率低于此值，视为「姿态输入不足」

CAT_FALL_MISS = "真实跌倒漏检"
CAT_LYING = "主动躺下被判为跌倒"
CAT_OCCLUDE = "遮挡/姿态缺失下仍触发"
CAT_FG = "前景/背景变化导致误报（形态+能量证据都弱）"
CAT_OTHER = "待人工复核"

FIELDS = ["video", "kind", "t_event_s", "gt_lying_t_s", "pred", "truth", "routes",
          "aspect", "hip_y", "torso_deg", "energy_peak", "energy_base", "energy_ratio",
          "energy_drop", "energy_width", "pose_cov_1s", "gt_frame_label",
          "error_reason", "review_status", "note"]


def gt_at(gt, fps, t):
    """事件时刻对应的官方帧标签（1=躺地 / 0=过渡 / -1=非躺卧；无标注返回 None）。"""
    frame = int(round(t * fps)) + 1
    for k in (frame, frame - 1, frame + 1):
        if k in gt:
            return gt[k]
    return None


def gt_lying_time(gt, fps):
    frames = sorted(f for f, lab in gt.items() if lab == 1)
    return (frames[0] - 1) / fps if frames else None


def pose_cov(seq, t, half=1.0):
    n = len(seq["feats"])
    lo = max(0, int((t - half) * seq["fps"]))
    hi = min(n, int((t + half) * seq["fps"]) + 1)
    seg = seq["feats"][lo:hi]
    if not seg:
        return float("nan")
    return sum(1 for f in seg if f["ok"]) / len(seg)


def geom_at(seq, t):
    idx = min(len(seq["feats"]) - 1, max(0, int(round(t * seq["fps"]))))
    f = seq["feats"][idx]
    return f["aspect"], f["hip_y"], f["angle"]


def classify(is_fall, hit, gt_label, routes, ratio, cov):
    if is_fall and not hit:
        return CAT_FALL_MISS, "机器规则判定"
    if gt_label == 1:
        return CAT_LYING, "机器规则判定（官方标注在该时刻为「躺地」）"
    if cov == cov and cov < POSE_LOW:
        return CAT_OCCLUDE, "机器规则判定（姿态覆盖率 < %.0f%%）" % (POSE_LOW * 100)
    if "B" in routes and (ratio != ratio or ratio < fd.CFG["e_ratio"]):
        return CAT_FG, "机器规则判定（仅 B 路 + 能量比未达阈值）"
    return CAT_OTHER, "待人工复核（机器无法可靠判断行为语义）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "output", "error_analysis.csv"))
    ap.add_argument("--md", default=os.path.join(ROOT, "docs", "error_analysis.md"))
    args = ap.parse_args()

    data, gtf, gta = A.load_all()
    issues, st = A.audit_dataset(data, gtf, gta)
    if issues:
        print("数据不完整，拒绝出报告（%d 项）：" % len(issues))
        for it in issues[:10]:
            print("  - " + it)
        return 3

    rows = []
    for item in data:
        seq, energy, is_fall = item["seq"], item["energy"], item["is_fall"]
        name = seq["name"]
        gt = (gtf if is_fall else gta).get(name.replace("-cam0", ""), {})
        kept, _ = A.chain(seq, energy, mode="AB2", gate="or")
        t_on = gt_lying_time(gt, seq["fps"])
        cy = [r["cy"] for r in seq["rows"]]

        hits, extras = [], []
        for ev in kept:
            t = ev["t_start"]
            # 只有跌倒序列才有「检出窗口」；ADL 序列的躺地标注用于原因分类，不构成检出
            if is_fall and t_on is not None and t_on - WIN_EARLY <= t <= t_on + WIN_LATE:
                hits.append(ev)
            else:
                extras.append(ev)

        if is_fall and not hits:
            # 整段没有事件落在标注窗口内 → 一次漏检（特征取标注躺地时刻）
            t = t_on if t_on is not None else 0.0
            ef = fd.energy_feats(energy, seq["fps"], t, cy)
            asp, hip, ang = geom_at(seq, t)
            cov = pose_cov(seq, t)
            rows.append({
                "video": name, "kind": "fall", "t_event_s": None,
                "gt_lying_t_s": None if t_on is None else round(t_on, 2),
                "pred": "no_event", "truth": "fall", "routes": "",
                "aspect": None if asp != asp else round(float(asp), 3),
                "hip_y": None if hip != hip else round(float(hip), 3),
                "torso_deg": None if ang != ang else round(float(ang), 1),
                "energy_peak": round(ef["peak"], 3), "energy_base": round(ef["base"], 3),
                "energy_ratio": None if ef["ratio"] != ef["ratio"] else round(float(ef["ratio"]), 2),
                "energy_drop": None if ef["drop"] != ef["drop"] else round(float(ef["drop"]), 3),
                "energy_width": round(ef["width"], 2),
                "pose_cov_1s": None if cov != cov else round(float(cov), 3),
                "gt_frame_label": 1,
                "error_reason": CAT_FALL_MISS, "review_status": "机器规则判定",
                "note": "整段未检出；另有 %d 个事件落在标注窗口外" % len(extras),
            })
            continue

        # 其余行都是「错误事件」：ADL 的误报，或跌倒片段里落在窗口外的额外事件
        for ev in extras:
            t = ev["t_start"]
            ef = fd.energy_feats(energy, seq["fps"], t, cy)
            asp, hip, ang = geom_at(seq, t)
            cov = pose_cov(seq, t)
            label = gt_at(gt, seq["fps"], t)
            # 传 is_fall=False：这里的语义是「误报事件」，不是「漏检」；
            # 漏检只在整段无检出时记一次（上面的分支）
            reason, status = classify(False, False, label, ev["routes"], ef["ratio"], cov)
            rows.append({
                "video": name, "kind": "fall_extra" if is_fall else "adl",
                "t_event_s": round(t, 2),
                "gt_lying_t_s": None if t_on is None else round(t_on, 2),
                "pred": "fall", "truth": "lying" if label == 1 else "adl",
                "routes": ev["routes"],
                "aspect": None if asp != asp else round(float(asp), 3),
                "hip_y": None if hip != hip else round(float(hip), 3),
                "torso_deg": None if ang != ang else round(float(ang), 1),
                "energy_peak": round(ef["peak"], 3), "energy_base": round(ef["base"], 3),
                "energy_ratio": None if ef["ratio"] != ef["ratio"] else round(float(ef["ratio"]), 2),
                "energy_drop": None if ef["drop"] != ef["drop"] else round(float(ef["drop"]), 3),
                "energy_width": round(ef["width"], 2),
                "pose_cov_1s": None if cov != cov else round(float(cov), 3),
                "gt_frame_label": label,
                "error_reason": reason, "review_status": status,
                "note": "同段视频：该事件不在标注窗口内（本段另有 %d 个检出事件）" % len(hits)
                        if is_fall else "",
            })

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    with io.open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- 汇总 ----
    from collections import Counter
    cnt = Counter(r["error_reason"] for r in rows)
    n_fall_seqs = st["fall"]
    misses = [r for r in rows if r["error_reason"] == CAT_FALL_MISS]
    fp_seq = sorted({r["video"] for r in rows if r["kind"] == "adl"})
    fp_ev = [r for r in rows if r["kind"] == "adl"]
    extra_ev = [r for r in rows if r["kind"] == "fall_extra"]

    md = []
    md.append("# 逐事件错误分析（规则系统 · 生产阈值）\n")
    md.append("> 生成：`python tools/error_analysis.py` → `output/error_analysis.csv` + 本文。\n"
              "> 口径：事件 = 融合后且通过能量门控的 `t_start`；检出窗口 = `[GT 躺地时刻 −1.0s, +2.0s]`。\n")
    md.append("## 1. 总体\n")
    md.append("| 指标 | 数值 |")
    md.append("|---|---|")
    md.append("| 跌倒序列 | %d 段，漏检 %d 段 |" % (n_fall_seqs, len(misses)))
    md.append("| ADL 序列 | %d 段，误报序列 %d 段 |" % (st["adl"], len(fp_seq)))
    md.append("| ADL 侧误报事件 | %d（分布在 %d/%d 段 ADL） |" % (len(fp_ev), len(fp_seq), st["adl"]))
    md.append("| 跌倒片段内的窗口外额外事件 | %d |" % len(extra_ev))
    md.append("")
    md.append("## 2. 原因分布（机器可判定的部分）\n")
    md.append("| 原因分类 | 事件数 | 判定方式 |")
    md.append("|---|---|---|")
    for k, v in cnt.most_common():
        how = "官方标注/覆盖率/路线+能量" if k != CAT_OTHER else "需人工看视频"
        md.append("| %s | %d | %s |" % (k, v, how))
    md.append("")
    md.append("> `%s` 不是「没分析」，而是**机器不该替人下结论**：这些事件的语义"
              "（弯腰捡东西 / 蹲下 / 坐下 / 其他）只能看视频确认。CSV 里保留了当时的全部特征，"
              "人工复核时按 `video + t_event_s` 定位即可。\n" % CAT_OTHER)

    md.append("## 3. 漏检明细\n")
    if misses:
        md.append("| 视频 | 标注躺地时刻 | 当时宽高比 | 髋高 | 躯干角 | 能量比 | 姿态覆盖率 |")
        md.append("|---|---|---|---|---|---|---|")
        for r in misses:
            md.append("| %s | %s s | %s | %s | %s | %s | %s |"
                      % (r["video"], r["gt_lying_t_s"], r["aspect"], r["hip_y"],
                         r["torso_deg"], r["energy_ratio"], r["pose_cov_1s"]))
    else:
        md.append("无。")
    md.append("")

    md.append("## 4. ADL 误报：按原因列前 12 条\n")
    for cat in (CAT_LYING, CAT_OCCLUDE, CAT_FG, CAT_OTHER):
        sub = [r for r in fp_ev if r["error_reason"] == cat]
        if not sub:
            continue
        md.append("**%s**（%d 条）\n" % (cat, len(sub)))
        md.append("| 视频 | 时刻 | 路线 | 宽高比 | 能量比 | 下沉 | 姿态覆盖 |")
        md.append("|---|---|---|---|---|---|---|")
        for r in sub[:12]:
            md.append("| %s | %s s | %s | %s | %s | %s | %s |"
                      % (r["video"], r["t_event_s"], r["routes"], r["aspect"],
                         r["energy_ratio"], r["energy_drop"], r["pose_cov_1s"]))
        md.append("")

    md.append("## 5. 这个分析的边界\n")
    md.append("- 原因分类是**规则化初筛**：`主动躺下` 由官方逐帧标注支持；`姿态缺失` 由覆盖率支持；"
              "`前景/背景变化` 由「仅 B 路 + 能量比低于门控阈值」支持；其余一律 `待人工复核`。")
    md.append("- 不能回答「为什么这个人蹲下时宽高比会到 1.3」这类问题——那需要逐帧看原始画面。")
    md.append("- 事件时刻取 `t_start`（形态翻转起点），比 `t_confirmed` 早 5 帧左右，"
              "所以表里的特征描述的是「动作刚开始」而不是「已经躺平」。")
    md.append("")

    with io.open(args.md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("错误事件 %d 条（ADL %d / 跌倒片段额外 %d）；漏检 %d 段；ADL 误报序列 %d；原因分布 %s"
          % (len(rows), len(fp_ev), len(extra_ev), len(misses), len(fp_seq), dict(cnt)))
    print("写入 %s\n     %s" % (args.csv, args.md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
