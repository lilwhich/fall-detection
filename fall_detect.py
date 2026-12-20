# -*- coding: utf-8 -*-
"""
跌倒检测课程任务 —— A+B 双路对照检测器
  路线 A: MediaPipe Pose 姿态特征 + 形态翻转规则
          特征: 关键点包围盒宽高比、髋部高度、躯干-竖直夹角
          判定: 高瘦(站) -> 矮胖且持续(躺), 或髋部明显下降 => 记 1 次跌倒
  路线 B: MOG2 背景建模 + 目标框几何
          特征: 最大前景框宽高比、质心高度
          判定: 高瘦框 -> 矮胖框持续 => 记 1 次跌倒
输出: 标注视频 / 特征曲线图 / results.json
用法: python fall_detect.py <视频路径...>
"""
import sys, os, math, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

import mediapipe as mp

# ---------------- 参数 ----------------
CFG = {
    # 路线 A
    "asp_tall": 1.10,      # A路宽高比 < 1.10 视为高瘦(站/走)
    "asp_wide": 1.25,      # A路宽高比 > 1.25 视为矮胖(躺)
    "hip_rise": 0.06,      # 髋部y相对上升(下坠)阈值(归一化)
    "lie_frames": 5,       # 矮胖需持续帧数
    "pose_scale": 2.0,     # 姿态提取前放大倍数(小人场景)
    # 路线 B
    "b_min_area": 0.004,   # 前景最小面积(帧面积比例)
    "b_history": 500,      # 背景记忆帧数(防吸收静止人体)
    "b_varthr": 20,        # 背景差分灵敏度
    "b_tall": 1.05,        # B路宽高比 < 1.05 视为高瘦
    "b_wide": 1.25,        # B路宽高比 > 1.25 视为矮胖
    "b_wide_frames": 5,    # 矮胖持续帧数
    "b_carry": 15,         # 前景丢失时沿用旧框的最大帧数
    "b_cy_rise": 0.04,     # B路质心下坠阈值
    # B路边缘兜底(仅当A/B两路都无检出时启用)
    "b_soft": 1.18,        # 边缘宽高比: 未达1.25但已明显变横
    "b_soft_area": 0.40,   # 前景框面积相对基线的偏离比例(倒地铺开/被压扁)
    "b_hold_sec": 0.50,    # 边缘证据需持续秒数(排除弯腰后直起)
    # B路姿态一致性否决（防止 MOG2 浅色衣/背景碎片被误框为横向框）
    "b_pose_veto": True,   # 仅当 A 路在事件段内高覆盖且明确高瘦直立时否决
    "b_veto_cov": 0.80,    # 段内原始姿态有效帧占比阈值
    "b_veto_asp": 0.60,    # 段内原始姿态宽高比上限（站立典型 0.2~0.45）
    "b_veto_ang": 25.0,    # 段内原始躯干-竖直夹角上限（°）
    # 能量门控(第三路确认, 作用于融合后的事件)
    "e_gate": True,        # 是否启用能量门控
    "e_ratio": 2.48,       # 能量峰值比阈值 = 事件前1s峰值 / 前2~3s基线中位数
    "e_drop": 0.235,       # 前景质心下沉阈值(占画面高比例)
    "e_mode": "or",        # "or"(任一满足) | "and" | "ratio" | "drop"
}
MP_POSE = mp.solutions.pose
MP_DRAW = mp.solutions.drawing_utils


def pose_scale_for(w, h):
    """姿态推理的放大倍数: 仅对低分辨率小画面（长边 < 480px，如 URFD 320x240）放大；
    640x480+ 保持原生 1.0x，避免 2x 双线性放大软化边缘导致 BlazePose 漏检（1.mp4 实测 34.1% -> 48.4%）。"""
    if max(w, h) >= 480:
        return 1.0
    s = CFG["pose_scale"]
    long_side = max(w, h) * s
    if long_side > 1280:
        s = 1280.0 / max(w, h)
    return max(1.0, s)


def smooth(x, k=3):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="same")


def fill_nan(a):
    a = np.asarray(a, dtype=float).copy()
    n = np.isnan(a)
    if n.all() or (~n).sum() == 0:
        return a
    a[n] = np.interp(np.flatnonzero(n), np.flatnonzero(~n), a[~n])
    return a


# ---------------- 路线 A: 姿态 ----------------
def run_route_a(path, annot_path=None, cb=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    writer = None
    if annot_path:
        writer = cv2.VideoWriter(annot_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    feats, idx = [], 0
    pose = MP_POSE.Pose(static_image_mode=False, model_complexity=1,
                        min_detection_confidence=0.3, min_tracking_confidence=0.3)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        s = pose_scale_for(W, H)
        big = cv2.resize(frame, None, fx=s, fy=s) if s > 1 else frame
        res = pose.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
        f = {"t": t, "ok": False, "hip_y": np.nan, "angle": np.nan, "aspect": np.nan}
        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            need = [11, 12, 23, 24]  # 双肩+双髋
            if min(lm[i].visibility for i in need) > 0.3:
                sh = np.array([(lm[11].x + lm[12].x) / 2, (lm[11].y + lm[12].y) / 2])
                hp = np.array([(lm[23].x + lm[24].x) / 2, (lm[23].y + lm[24].y) / 2])
                v = hp - sh
                ang = math.degrees(math.atan2(abs(v[0]), abs(v[1]))) if abs(v[1]) > 1e-6 else 90.0
                xs = [lm[i].x for i in range(33) if lm[i].visibility > 0.3]
                ys = [lm[i].y for i in range(33) if lm[i].visibility > 0.3]
                f.update(ok=True, hip_y=float(hp[1]), angle=float(ang),
                         aspect=float((max(xs) - min(xs)) / max(max(ys) - min(ys), 1e-6)))
            if annot_path:
                f["_lm"] = res.pose_landmarks
        feats.append(f)
        idx += 1
        if cb and total and idx % 5 == 0:
            cb(min(1.0, idx / total))
    pose.close(); cap.release()
    return feats, fps, (W, H), writer


def _aspect_run_events(asp, ok_mask, ref, fps, wide_thr, tall_thr, need_frames,
                       ref_rise, pre_sec=1.5, ref_mode="hip"):
    """通用'高瘦->矮胖翻转'检测: 矮胖持续 need_frames 帧即候选,
       前置证据 = 1.5s 内出现过高瘦形态 或 参考量(髋部y/质心y)上升 ref_rise。"""
    events, run_len, run_start = [], 0, 0
    n = len(asp)
    for i in range(n + 1):
        wide = i < n and (not np.isnan(asp[i])) and asp[i] > wide_thr and ok_mask[i]
        if wide:
            if run_len == 0:
                run_start = i
            run_len += 1
        else:
            if run_len >= need_frames:
                j0 = run_start
                lo = max(j0 - int(pre_sec * fps), 0)
                pre = asp[lo:j0]
                has_tall = np.nanmin(pre) < tall_thr if len(pre) and (~np.isnan(pre)).any() else False
                hi = min(j0 + int(1.0 * fps), n)
                before = ref[lo:j0]
                after = ref[j0:hi]
                ref_ok = False
                if (~np.isnan(before)).any() and (~np.isnan(after)).any():
                    if ref_mode == "hip":   # y向下为正: 摔倒后变大(位置更低)
                        ref_ok = np.nanmax(after) - np.nanmin(before) > ref_rise
                    else:
                        ref_ok = np.nanmax(after) - np.nanmin(before) > ref_rise
                if has_tall or ref_ok:
                    events.append({"t_start": round(j0 / fps, 2),
                                   "t_confirmed": round((j0 + run_len - 1) / fps, 2),
                                   "t_start_idx": int(j0),
                                   "t_confirmed_idx": int(j0 + run_len - 1)})
            run_len = 0
    return events


def detect_falls_a(feats, fps):
    asp = fill_nan(smooth([f["aspect"] if f["ok"] else np.nan for f in feats], 3))
    hip = fill_nan(smooth([f["hip_y"] if f["ok"] else np.nan for f in feats], 3))
    ang = fill_nan(smooth([f["angle"] if f["ok"] else np.nan for f in feats], 3))
    okm = [f["ok"] for f in feats]
    ev = _aspect_run_events(asp, okm, hip, fps, CFG["asp_wide"], CFG["asp_tall"],
                            CFG["lie_frames"], CFG["hip_rise"], ref_mode="hip")
    for i, e in enumerate(ev):
        e["route"] = "A"
        e["id"] = "A%d" % i
    return ev, asp, hip, ang


# ---------------- 路线 B: 背景建模 ----------------
def run_route_b(path, cb=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    area_f = W * H
    bgs = cv2.createBackgroundSubtractorMOG2(history=CFG["b_history"],
                                             varThreshold=CFG["b_varthr"], detectShadows=True)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rows, idx, last_box, carry = [], 0, None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        mask = bgs.apply(frame)
        mask[mask == 127] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_a = None, 0
        for cn in cnts:
            a = cv2.contourArea(cn)
            if a > best_a and a > area_f * CFG["b_min_area"]:
                best, best_a = cv2.boundingRect(cn), a
        if best is None and last_box is not None and carry < CFG["b_carry"]:
            best, carry = last_box, carry + 1      # 静止被背景吸收时惯性跟随
        elif best is not None:
            last_box, carry = best, 0
        t = idx / fps
        if best is None:
            rows.append({"t": t, "aspect": np.nan, "cy": np.nan, "box": None, "ok": False})
        else:
            x, y, bw, bh = best
            rows.append({"t": t, "aspect": bw / max(bh, 1e-6), "cy": (y + bh / 2) / H,
                         "box": (x, y, bw, bh), "ok": True})
        idx += 1
        if cb and total and idx % 5 == 0:
            cb(min(1.0, idx / total))
    cap.release()
    return rows, fps, (W, H)


def detect_falls_b(rows, fps):
    asp = fill_nan(smooth([r["aspect"] if r["ok"] else np.nan for r in rows], 3))
    cy = fill_nan(smooth([r["cy"] if r["ok"] else np.nan for r in rows], 3))
    okm = [r["ok"] for r in rows]
    ev = _aspect_run_events(asp, okm, cy, fps, CFG["b_wide"], CFG["b_tall"],
                            CFG["b_wide_frames"], CFG["b_cy_rise"], ref_mode="cy")
    for i, e in enumerate(ev):
        e["route"] = "B"
        e["id"] = "B%d" % i
    return ev, asp, cy


def detect_falls_b_soft(rows, fps):
    """B路边缘兜底: 宽高比没到 1.25, 但形态与面积同时异动且持续躺卧。

    只在前两级(A、B)都沉默时启用。用于低对比/斜躺/重编码导致形态信号偏弱的漏检:
    asp 只从 0.96 涨到 1.24 这种"差一点"的情形, 靠面积偏离 + 持续时间补回来。
    判定: asp > 1.18 持续 ≥0.5s, 且前景框面积相对基线偏离 >40%,
          且前置证据满足「1.5s 内曾出现过直立形态」或「质心下沉 >0.04」（or，兜底宁宽勿漏）。
    """
    asp = fill_nan(smooth([r["aspect"] if r["ok"] else np.nan for r in rows], 3))
    cy = fill_nan(smooth([r["cy"] if r["ok"] else np.nan for r in rows], 3))
    area = np.array([(r["box"][2] * r["box"][3]) if (r["ok"] and r["box"]) else np.nan
                     for r in rows], dtype=float)
    okm = [r["ok"] for r in rows]
    n = len(asp)
    hold = max(5, int(round(CFG["b_hold_sec"] * fps)))
    pre_n = max(3, int(round(1.5 * fps)))
    events, run, start, base0 = [], 0, 0, np.nan

    def settle():
        if run < hold:
            return
        lo = max(start - pre_n, 0)
        pre = asp[lo:start]
        has_tall = (~np.isnan(pre)).any() and np.nanmin(pre) < CFG["b_tall"]
        hi = min(start + int(1.0 * fps), n)
        rise = np.nan
        if (~np.isnan(cy[lo:start])).any() and (~np.isnan(cy[start:hi])).any():
            rise = np.nanmax(cy[start:hi]) - np.nanmin(cy[lo:start])
        if has_tall or (not np.isnan(rise) and rise > CFG["b_cy_rise"]):
            events.append({"t_start": round(start / fps, 2),
                           "t_confirmed": round((start + run - 1) / fps, 2),
                           "t_start_idx": int(start),
                           "t_confirmed_idx": int(start + run - 1),
                           "route": "B2",
                           "id": "B2-%d" % len(events)})

    for i in range(n):
        hit = False
        if okm[i] and not np.isnan(asp[i]) and asp[i] > CFG["b_soft"]:
            if run == 0:
                seg = area[max(i - pre_n, 0):i]
                seg = seg[~np.isnan(seg)]
                if len(seg) >= 3:
                    base0 = float(np.median(seg))
                    start = i
            if not np.isnan(base0) and base0 > 0 and not np.isnan(area[i]) \
               and abs(area[i] / base0 - 1.0) > CFG["b_soft_area"]:
                run += 1
                hit = True
        if not hit:
            settle()
            run, base0 = 0, np.nan
    settle()
    return events


# ---------------- 路线 C: 帧差运动能量 ----------------
def motion_energy(path, cb=None):
    """逐帧帧差运动能量: 320x240 灰度 -> 5x5 高斯 -> 与上一帧逐像素差绝对值取平均。

    单位是「灰度级/帧」, 理论范围 0~255, 实测量级 0~2.5。数值只反映画面变化量,
    不区分变化来自人、影子还是光照, 因此只做「确认」不做「定罪」。
    """
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    prev, out, idx = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(cv2.resize(g, (320, 240)), (5, 5), 0)
        out.append(0.0 if prev is None
                   else float(np.abs(g.astype(np.int16) - prev.astype(np.int16)).mean()))
        prev = g
        idx += 1
        if cb and total and idx % 5 == 0:
            cb(min(1.0, idx / total))
    cap.release()
    return out, fps


def energy_feats(energy, fps, t, cy=None):
    """事件时刻 t 处的能量特征。cy 为 B 路质心序列(可选), 用于算下沉幅度。"""
    def win(t0, t1):
        a = max(0, int(round(t0 * fps)))
        b = min(len(energy), int(round(t1 * fps)))
        return energy[a:b] if b > a else []

    base = win(t - 3.0, t - 1.0) or win(0, max(0.5, t - 0.5))
    act = win(t - 1.0, t + 0.3)
    post = win(t + 0.8, t + 2.0)
    b = float(np.median(base)) if base else 0.0
    pk = float(max(act)) if act else 0.0
    ps = float(np.median(post)) if post else 0.0
    half = (b + pk) / 2
    width = sum(1 for v in act if v > half) / fps if act else 0.0
    drop = np.nan
    if cy is not None:
        seg = cy[max(0, int((t - 1.0) * fps)):int((t + 0.3) * fps) + 1]
        seg = [v for v in seg if v is not None and not np.isnan(v)]
        if len(seg) >= 3:
            drop = max(seg) - min(seg)
    return {"base": b, "peak": pk,
            "ratio": (pk / b) if b > 1e-6 else np.nan,
            "width": width, "post": ps,
            "settle": (ps / pk) if pk > 1e-6 else np.nan,
            "drop": drop}


def filter_b_with_pose(ev_b, feats, rows=None):
    """B路误报否决: 若姿态 A 路在事件段 [t_start_idx, t_confirmed_idx] 内高覆盖且明确高瘦直立，
    并且（提供 rows 时）B 路前景质心位于姿态髋部高度或上方（median(b_cy) <= median(a_hip)），
    说明该横向框来自上半身前景碎片/背景差分噪声（如浅色衣物经过门框），予以否决。

    - 使用原始 feats[i]（未插值、未平滑），A 路丢失关键点时绝不误否决。
    - 保留 b_cy > a_hip 的情形：防止 A 路偶发卡死在直立幻觉框而人已真实倒地（如 fall-13-cam0）。
    """
    if not CFG.get("b_pose_veto") or not ev_b:
        return list(ev_b), []
    n = len(feats)
    kept, vetoed = [], []
    cov_thr = CFG["b_veto_cov"]
    asp_thr = CFG["b_veto_asp"]
    ang_thr = CFG["b_veto_ang"]
    for e in ev_b:
        i0 = max(0, int(e.get("t_start_idx", 0)))
        i1 = min(n - 1, int(e.get("t_confirmed_idx", i0)))
        seg = feats[i0:i1 + 1]
        if not seg:
            kept.append(e)
            continue
        ok_seg = [f for f in seg if f.get("ok")
                  and not np.isnan(f.get("aspect", np.nan))
                  and not np.isnan(f.get("angle", np.nan))]
        cov = len(ok_seg) / float(len(seg))
        upright = (cov >= cov_thr and ok_seg
                   and max(f["aspect"] for f in ok_seg) < asp_thr
                   and max(f["angle"] for f in ok_seg) < ang_thr)
        upper_frag = True
        if upright and rows is not None:
            hips = [f["hip_y"] for f in ok_seg if not np.isnan(f.get("hip_y", np.nan))]
            bcys = [rows[i]["cy"] for i in range(i0, min(i1 + 1, len(rows)))
                    if rows[i].get("ok") and not np.isnan(rows[i].get("cy", np.nan))]
            if hips and bcys:
                upper_frag = float(np.median(bcys)) <= float(np.median(hips))
        if upright and upper_frag:
            vetoed.append(e)
        else:
            kept.append(e)
    return kept, vetoed


def fuse_events(ev_a, ev_b, window=1.0):
    """两路事件去重合并: 同一动作被两路各自抓到时(相距 < window)只计一次。

    融合事件带稳定 id（F0,F1…）与成员列表 members=[{id,route,t_start_idx,t_confirmed_idx}]，
    供 demo_export 只按 id 关联，不再依赖浮点时间戳等值匹配。
    """
    out = []
    raw = sorted(list(ev_a) + list(ev_b), key=lambda x: x["t_start"])
    for pos, e in enumerate(raw):
        mid = e.get("id") or ("raw%d" % pos)
        mem = {"id": mid, "route": e.get("route", "?"),
               "t_start_idx": e.get("t_start_idx"),
               "t_confirmed_idx": e.get("t_confirmed_idx")}
        if out and abs(e["t_start"] - out[-1]["t_start"]) < window:
            out[-1]["routes"] += "+" + e.get("route", "?")
            out[-1]["members"].append(mem)
            continue
        out.append({"id": "F%d" % len(out),
                    "t_start": e["t_start"],
                    "t_confirmed": e.get("t_confirmed", e["t_start"]),
                    "routes": e.get("route", "?"),
                    "members": [mem]})
    return out


def gate_events(events, energy, fps, cy=None):
    """能量门控: 用帧差能量与质心下沉确认融合事件, 返回 (保留, 否决)。

    动机: 形态只能判断「躺下了」, 分不清「跌倒」与「主动躺下」; 能量峰值比在
    URFD 上区分二者的单阈值准确率为 97.8%。阈值取 2.48 而非 3.0, 是因为 3.0
    会误杀课内视频 1.mp4(实测 ratio=2.78) —— 详见 docs/energy_gate.md。
    """
    kept, dropped = [], []
    for e in events:
        f = energy_feats(energy, fps, e["t_start"], cy)
        ok_r = (not np.isnan(f["ratio"])) and f["ratio"] >= CFG["e_ratio"]
        ok_d = (not np.isnan(f["drop"])) and f["drop"] >= CFG["e_drop"]
        mode = CFG["e_mode"]
        if mode == "and":
            ok = ok_r and ok_d
        elif mode == "ratio":
            ok = ok_r
        elif mode == "drop":
            ok = ok_d
        else:
            ok = ok_r or ok_d
        item = dict(e)
        item["energy"] = {k: (None if np.isnan(v) else round(float(v), 4))
                          for k, v in f.items()}
        item["gate_pass"] = bool(ok)
        (kept if (ok or not CFG["e_gate"]) else dropped).append(item)
    return kept, dropped


def detect(path, cb=None, annot_path=None):
    """单次跑完 A/B/C 三路并给出最终事件。process() 与 demo_export 都走这里,
    保证命令行、演示台、上传处理三条路径的判定完全一致。"""
    feats, fps, (W, H), writer = run_route_a(
        path, annot_path, cb=(lambda f: cb(0.55 * f)) if cb else None)
    ev_a, asp_a, hip, ang = detect_falls_a(feats, fps)
    rows, fps_b, _ = run_route_b(
        path, cb=(lambda f: cb(0.55 + 0.40 * f)) if cb else None)
    ev_b, asp_b, cy = detect_falls_b(rows, fps_b)
    ev_b, ev_b_vetoed = filter_b_with_pose(ev_b, feats, rows)
    ev_b2 = []
    if not ev_a and not ev_b:          # 两级都沉默时才启用边缘兜底
        ev_b2 = detect_falls_b_soft(rows, fps_b)
        ev_b2, b2_vetoed = filter_b_with_pose(ev_b2, feats, rows)
        ev_b_vetoed.extend(b2_vetoed)
        ev_b = ev_b2
    energy, _ = motion_energy(
        path, cb=(lambda f: cb(0.95 + 0.05 * f)) if cb else None)
    fused = fuse_events(ev_a, ev_b)
    kept, dropped = gate_events(fused, energy, fps, cy)
    return {"feats": feats, "rows": rows, "energy": energy, "writer": writer,
            "fps": fps, "fps_b": fps_b, "size": (W, H),
            "asp_a": asp_a, "hip": hip, "ang": ang, "asp_b": asp_b, "cy": cy,
            "ev_a": ev_a, "ev_b": ev_b, "ev_b2": ev_b2, "b_vetoed": ev_b_vetoed,
            "fused_raw": fused, "events": kept, "rejected": dropped}


# ---------------- 主流程 ----------------
def process(path, outdir):
    name = os.path.splitext(os.path.basename(path))[0]
    annot = os.path.join(outdir, f"{name}_annot.mp4")

    R = detect(path, annot_path=annot)
    feats, rows, energy, writer = R["feats"], R["rows"], R["energy"], R["writer"]
    fps, (W, H) = R["fps"], R["size"]
    asp_a, hip, ang, asp_b, cy_b = R["asp_a"], R["hip"], R["ang"], R["asp_b"], R["cy"]
    ev_a, ev_b, ev_b2 = R["ev_a"], R["ev_b"], R["ev_b2"]
    fused, rejected = R["events"], R["rejected"]
    if ev_b2:
        print(f"[兜底] 形态信号偏弱, 由B2边缘路径补报: {[e['t_start'] for e in ev_b2]}")
    for e in rejected:
        print(f"[门控] 否决 t={e['t_start']}s ({e['routes']}): "
              f"ratio={e['energy']['ratio']} drop={e['energy']['drop']}")
    ev_times = [e["t_start"] for e in fused]

    # ---- 标注视频 ----
    cap = cv2.VideoCapture(path)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if idx < len(feats) and feats[idx].get("_lm") is not None:
            MP_DRAW.draw_landmarks(frame, feats[idx]["_lm"], MP_POSE.POSE_CONNECTIONS)
        if idx < len(asp_a) and not np.isnan(asp_a[idx]):
            st = "STAND" if asp_a[idx] < CFG["asp_tall"] else \
                 ("LYING" if asp_a[idx] > CFG["asp_wide"] else "TILT")
            if any(abs(t - et) < 0.5 for et in ev_times):
                st, col = "FALL!", (0, 0, 255)
            else:
                col = (0, 200, 0) if st == "STAND" else ((0, 165, 255) if st == "TILT" else (255, 0, 0))
            cv2.putText(frame, f"{st} aspA={asp_a[idx]:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        rb = rows[idx] if idx < len(rows) else None
        if rb and rb.get("box"):
            x, y, bw, bh = rb["box"]
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.putText(frame, f"aspB={rb['aspect']:.2f}", (10, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"t={t:.2f}s", (10, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
        idx += 1
    cap.release(); writer.release()

    # ---- 特征曲线 ----
    ts = [f["t"] for f in feats]
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(ts, hip, "b-", label="A路:髋部高度(越大越低)")
    axes[0].plot(ts, cy_b, "g--", label="B路:目标质心高度")
    for e in ev_times:
        for ax in axes:
            ax.axvline(e, color="r", ls=":", lw=2)
    axes[0].legend(fontsize=9); axes[0].set_ylabel("归一化y")
    axes[0].set_title(f"{name} 双路跌倒检测特征曲线(红线=检出跌倒)")
    axes[1].plot(ts, ang, "m-", label="A路:躯干-竖直夹角(°)")
    axes[1].legend(fontsize=9); axes[1].set_ylabel("角度(°)")
    axes[2].plot(ts, asp_a, "b-", label="A路:关键点框宽高比")
    axes[2].plot(ts, asp_b, "c--", label="B路:前景框宽高比")
    axes[2].axhline(CFG["asp_wide"], color="gray", ls="--", lw=1)
    axes[2].legend(fontsize=9); axes[2].set_ylabel("宽高比")
    te = [i / fps for i in range(len(energy))]
    axes[3].plot(te, energy, "r-", label="C路:帧差运动能量")
    for e in rejected:
        axes[3].axvline(e["t_start"], color="gray", ls="--", lw=1)
    axes[3].legend(fontsize=9); axes[3].set_ylabel("能量")
    axes[3].set_xlabel("时间(秒)")
    fig.tight_layout()
    curve = os.path.join(outdir, f"{name}_curve.png")
    fig.savefig(curve, dpi=130); plt.close(fig)

    # 产物路径写成相对项目根目录, 避免 results.json 里出现本机绝对路径
    root = os.path.dirname(os.path.abspath(outdir))
    rel = lambda p: os.path.relpath(p, root).replace("\\", "/")

    return {"video": path, "fps": round(fps, 2), "duration": round(len(feats) / fps, 2),
            "frames": len(feats),
            "fall_count_A": len(ev_a), "fall_count_B": len(ev_b), "fall_count_fused": len(fused),
            "events_A": ev_a, "events_B": ev_b, "events_fused": fused,
            "events_rejected": rejected,
            "gate": {"enabled": CFG["e_gate"], "mode": CFG["e_mode"],
                     "ratio": CFG["e_ratio"], "drop": CFG["e_drop"],
                     "rejected": len(rejected)},
            "annot_video": rel(annot), "curve_png": rel(curve)}


if __name__ == "__main__":
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(outdir, exist_ok=True)
    results = []
    for p in sys.argv[1:]:
        print(f"\n=== 处理 {p} ===")
        r = process(p, outdir)
        print(f"  时长 {r['duration']}s / {r['frames']}帧")
        print(f"  A路(姿态) 检出 {r['fall_count_A']} 次: {[e['t_start'] for e in r['events_A']]}")
        print(f"  B路(背景建模) 检出 {r['fall_count_B']} 次: {[e['t_start'] for e in r['events_B']]}")
        print(f"  融合结论 {r['fall_count_fused']} 次: {[(e['t_start'], e['routes']) for e in r['events_fused']]}")
        results.append(r)
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n结果已写入 output/results.json")
