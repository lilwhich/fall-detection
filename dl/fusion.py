# -*- coding: utf-8 -*-
"""两阶段混合融合引擎（Rule b_pose_veto 提候选 + MLP/TCN 集成语义复核 + 低覆盖兜底）。

设计原则
--------
1. 高召回触发：沿用 `fall_detect.detect()`（A/B 双路 + b_pose_veto + C 路能量门控）。
   URFD 70 段实测召回 29/30（96.7%），已剔除浅色衣物/背景碎片引发的 B 路直立误报。
2. 高精确复核：当事件 `[t0 - margin, t0 + margin]` 内存在深度学习滑窗结果时，
   用 `w_mlp * p_fall(MLP) + (1 - w_mlp) * p_fall(TCN)` 复核是否为真实跌倒
   （过滤主动躺下、蹲低阴影与弯腰误报）。
3. 零盲区兜底：若事件周围无可用深度学习窗口（片短/姿态丢点），自动保留规则+能量判定，
   显式标注 `fallback_no_dl`，避免像 `1.mp4` 那样因上游丢点静默漏报。

注：URFD 70 段 strict nested OOF（折外预测、零泄漏，models_full_nested 权重，
    跨机位 2.mp4 实测 MLP 0.999 / TCN 0.976）实测（w_mlp=0.6, p_thr=0.50）：
    TP=28/30 (93.3%), FP=1 (ADL 1/40, fall_extra 0), Precision=0.966, F1=0.949。
    当整段姿态覆盖率低于 min_pose_rate (0.65) 时（如 1.mp4 仅 48.4%），
    DL 无法完整看到跌倒过程，自动保留规则+能量判定（fallback_low_pose）。
"""

W_MLP_DEFAULT = 0.6
P_THR_DEFAULT = 0.50
MARGIN_DEFAULT = 1.0
MIN_POSE_RATE_DEFAULT = 0.65


def _aligned_fall_probs(dl_dict, w_mlp=W_MLP_DEFAULT):
    """返回 [(t_sec, p_fall, source)]，按时间升序排列。"""
    if not isinstance(dl_dict, dict):
        return []
    m = dl_dict.get("mlp") if isinstance(dl_dict.get("mlp"), dict) else None
    t = dl_dict.get("tcn") if isinstance(dl_dict.get("tcn"), dict) else None
    m_ok = bool(m and m.get("probs") and m.get("times"))
    t_ok = bool(t and t.get("probs") and t.get("times"))

    if m_ok and t_ok:
        m_map = {round(float(ts), 3): float(p[1]) for ts, p in zip(m["times"], m["probs"])}
        t_map = {round(float(ts), 3): float(p[1]) for ts, p in zip(t["times"], t["probs"])}
        keys = sorted(set(m_map) & set(t_map))
        if keys:
            return [(k, w_mlp * m_map[k] + (1.0 - w_mlp) * t_map[k], "mlp+tcn") for k in keys]

    if m_ok:
        return [(float(ts), float(p[1]), "mlp") for ts, p in zip(m["times"], m["probs"])]
    if t_ok:
        return [(float(ts), float(p[1]), "tcn") for ts, p in zip(t["times"], t["probs"])]
    return []


def fuse_rule_and_dl(rule_events, dl_dict, w_mlp=W_MLP_DEFAULT,
                     p_thr=P_THR_DEFAULT, margin_sec=MARGIN_DEFAULT,
                     min_win_cov=0.0, min_pose_rate=MIN_POSE_RATE_DEFAULT):
    """对规则确认事件执行两阶段语义复核，返回 dict(events, rejected, ...)。

    rule_events 兼容两种输入：
      - `fall_detect.detect()["events"]`（含 `t_start`、`routes`）
      - `output/demo/*.json["events"]`（含 `t`、`route`、`gate`；仅处理 `gate == "通过"` 的行）
    """
    dl_pts = _aligned_fall_probs(dl_dict, w_mlp=w_mlp)
    # 收集窗口姿态覆盖率与整段姿态检出率；上游丢点严重时 DL 不参与否决
    cov_map = {}
    pose_rates = []
    if isinstance(dl_dict, dict):
        for k in ("mlp", "tcn"):
            md = dl_dict.get(k)
            if isinstance(md, dict):
                if md.get("pose_rate") is not None:
                    pose_rates.append(float(md["pose_rate"]))
                if md.get("times") and md.get("pose_cov"):
                    for ts, c in zip(md["times"], md["pose_cov"]):
                        rk = round(float(ts), 3)
                        cov_map[rk] = min(cov_map.get(rk, float(c)), float(c))
    low_pose_video = bool(pose_rates and min(pose_rates) < min_pose_rate)

    kept, vetoed = [], []
    for ev in (rule_events or []):
        if "gate" in ev and ev["gate"] != "通过":
            continue
        t0 = float(ev["t_start"] if "t_start" in ev else ev["t"])
        route = ev.get("routes") or ev.get("route") or "?"
        near = []
        for ts, pf, src in dl_pts:
            if (t0 - margin_sec) <= ts <= (t0 + margin_sec):
                if min_win_cov > 0 and cov_map.get(round(ts, 3), 1.0) < min_win_cov:
                    continue
                near.append((ts, pf, src))
        item = dict(ev)
        item["t"] = round(t0, 3)
        item["rule_route"] = route
        if low_pose_video:
            item["fusion_reason"] = "fallback_low_pose"
            item["fusion_prob"] = None
            item["fusion_source"] = "rule"
            kept.append(item)
            continue
        if not near:
            item["fusion_reason"] = "fallback_no_dl"
            item["fusion_prob"] = None
            item["fusion_source"] = "rule"
            kept.append(item)
            continue
        best_ts, best_pf, best_src = max(near, key=lambda x: x[1])
        item["fusion_prob"] = round(float(best_pf), 4)
        item["fusion_peak_t"] = round(float(best_ts), 3)
        item["fusion_source"] = best_src
        if best_pf >= p_thr:
            item["fusion_reason"] = "dl_confirmed"
            kept.append(item)
        else:
            item["fusion_reason"] = "dl_vetoed"
            vetoed.append(item)

    return {
        "mode": "hybrid",
        "w_mlp": float(w_mlp),
        "p_thr": float(p_thr),
        "margin_sec": float(margin_sec),
        "n_candidates": len(kept) + len(vetoed),
        "events": kept,
        "rejected": vetoed,
        "fall_count": len(kept),
    }
