# -*- coding: utf-8 -*-
"""
演示数据导出：逐帧动作标签 + 分段 + 事件，供 demo.html 前端使用。
用法: python demo_export.py videos/1.mp4 videos/2.mp4
输出: output/demo/<名称>.json
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fall_detect as fd


def motion_energy(path):
    """帧差运动能量。实现已收进 fall_detect.motion_energy, 这里保留同名入口兼容旧调用。"""
    return fd.motion_energy(path)


def label_states(feats, asp_a, hip, ang, rows, asp_b, cy, fps, energy):
    """逐帧动作标签：形态融合为主，帧差能量兜底。"""
    n = len(feats)
    d_hip = np.gradient(fd.fill_nan(hip)) * fps
    d_asp = np.gradient(fd.fill_nan(asp_a)) * fps
    frames = []
    for i in range(n):
        t = feats[i]["t"]
        a_ok = feats[i]["ok"] and not np.isnan(asp_a[i])
        eb = asp_b[i] if i < len(asp_b) else np.nan
        # 形态融合: 通常取两路较大值，避免姿态模型在躺卧帧"幻觉"成立姿；
        # 但若姿态 A 路原始值可靠且明确高瘦直立（与 B 路一致性否决同口径），不被碎片前景框覆写为倒地。
        a_upright = (a_ok and fd.CFG.get("b_pose_veto")
                     and not np.isnan(feats[i].get("aspect", np.nan))
                     and not np.isnan(feats[i].get("angle", np.nan))
                     and feats[i]["aspect"] < fd.CFG["b_veto_asp"]
                     and feats[i]["angle"] < fd.CFG["b_veto_ang"])
        cand = [x for x in (asp_a[i] if a_ok else np.nan,
                            np.nan if a_upright else eb) if not np.isnan(x)]
        aspect = max(cand) if cand else np.nan
        src = "pose" if (a_ok and aspect == asp_a[i]) else ("bg" if not np.isnan(eb) else "none")
        drop = abs(d_hip[i]) if a_ok else 0.0
        e = energy[i] if i < len(energy) else 0.0
        if not np.isnan(aspect) and aspect > fd.CFG["asp_wide"]:
            st = "倒地"
        elif not np.isnan(aspect) and aspect > fd.CFG["asp_tall"]:
            st = "倾斜"
        elif drop > 0.35 or abs(d_asp[i]) > 2.0:
            st = "下坠"
        elif not np.isnan(aspect):
            st = "站立/行走"
        else:
            st = "静止"
        frames.append({
            "idx": i,
            "t": round(t, 2),
            "state": st,
            "src": src,
            "energy": round(e, 2),
            "asp": None if np.isnan(aspect) else round(float(aspect), 2),
            "hip": None if np.isnan(hip[i]) else round(float(hip[i]), 3),
            "ang": None if np.isnan(ang[i]) else round(float(ang[i]), 1),
            "cy": None if (i >= len(cy) or np.isnan(cy[i])) else round(float(cy[i]), 3),
            "v": round(float(d_hip[i]), 2) if a_ok else None,
        })
    return frames


LAB_DOWN = 4


def postprocess_states(frames, fps):
    """时序平滑: 5帧真多数表决(票数相同才优先倒地) + 倒地迟滞(需连续6帧形态回落才退出), 消除单帧抖动。"""
    order = ["静止", "站立/行走", "倾斜", "下坠", "倒地"]
    lab = [order.index(f["state"]) if f["state"] in order else 0 for f in frames]
    n = len(lab)
    sm = []
    for i in range(n):
        w = lab[max(0, i - 2):min(n, i + 3)]
        counts = {v: w.count(v) for v in set(w)}
        # 真多数表决: 先比出现次数，平票时才优先保留倒地
        best = max(counts.items(), key=lambda kv: (kv[1], kv[0] == LAB_DOWN))[0]
        sm.append(best)
    # 迟滞: 倒地状态锁定, 需连续 6 帧形态明确回落(<1.05)才解锁
    out, state, relax = [], None, 0
    for i, f in enumerate(frames):
        st = sm[i]
        low = (f["asp"] is not None and f["asp"] < 1.05
               and (f.get("energy") or 0) > 0.5)   # 必须有真实动作才允许解锁
        if state == LAB_DOWN:
            relax = relax + 1 if low else 0
            st = state if relax < 6 else st
        else:
            relax = 0
        state = st
        out.append({**f, "state": order[st]})
    return out


def build_segments(frames, fps, min_dur=0.20):
    """按状态切段；最短时长用帧索引跨度判断（span/fps >= min_dur），不依赖两位小数秒值。

    每段带 start_idx/end_idx（首末帧索引，闭区间），供事件关联与边界测试使用。
    旧实现里“短碎片并入前一段”的分支在过滤之后永远不可达，已移除。
    """
    if not frames:
        return []
    segs, cur = [], None
    for pos, f in enumerate(frames):
        idx = f.get("idx", pos)
        if cur is None or f["state"] != cur["label"]:
            if cur is not None and (cur["end_idx"] - cur["start_idx"]) / float(fps) >= min_dur - 1e-9:
                segs.append(cur)
            cur = {"label": f["state"], "start": f["t"], "end": f["t"],
                   "start_idx": idx, "end_idx": idx}
        else:
            cur["end"] = f["t"]
            cur["end_idx"] = idx
    if cur is not None and (cur["end_idx"] - cur["start_idx"]) / float(fps) >= min_dur - 1e-9:
        segs.append(cur)
    return segs


HIT_SEC = 0.8                   # 原始事件触发帧与倒地子段首个宽高比翻转帧的命中半径（严格 <）
ERR_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "output", "event_link_errors.jsonl")


class EventLinkError(Exception):
    """原始事件与融合簇/导出段之间无法按 id 建立唯一关联（数据完整性异常）。"""


def _gate_note(ev):
    if not ev or "energy" not in ev:
        return ""
    en = ev["energy"]
    return "能量峰值比 %s，质心下沉 %s" % (
        "—" if en.get("ratio") is None else "%.2f" % en["ratio"],
        "—" if en.get("drop") is None else "%.3f" % en["drop"])


def log_link_error(err, video="", name=""):
    """关联失败单独追加到事件关联错误日志；成功导出 JSON 不夹带错误字段。"""
    try:
        os.makedirs(os.path.dirname(ERR_LOG), exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
               "video": video, "name": name,
               "stage": "event_link", "missing_id": getattr(err, "missing_id", None),
               "message": str(err)}
        with open(ERR_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _evidence(f_ev):
    parts = []
    if f_ev.get("asp"):
        parts.append("宽高比 %s" % f_ev["asp"])
    if f_ev.get("hip") is not None:
        parts.append("髋部高度 %s" % f_ev["hip"])
    if f_ev.get("ang") is not None:
        parts.append("躯干角 %s°" % f_ev["ang"])
    return "，".join(parts) or "前景形态翻转"


def _validate_event_graph(raw_all, kept, rejected):
    """export_events 入口的全局完整性校验：先于任何分段/命中计算，与事件是否命中倒地段无关。

    校验项：
      1. raw_all 原始事件 id 非空且全局唯一，t_start_idx 为整型；
      2. kept/rejected 簇 id 非空，同类内不重复，且 kept 与 rejected 不交叉；
      3. 每个簇必须有非空 members，成员 id 必须能在 raw_all 中找到；
      4. member id 全局唯一（同簇重复、跨簇重复均报错）；
      5. kept+rejected 的成员并集必须完整覆盖 raw_all（不命中任何倒地段的孤立事件也不允许漏掉）。
    """
    raw_by_id = {}
    for e in raw_all or []:
        eid = e.get("id")
        if not eid:
            raise EventLinkError("原始事件缺少 id（t_start=%r）" % (e.get("t_start"),))
        if eid in raw_by_id:
            raise EventLinkError("原始事件 id 重复: %s" % eid)
        if not isinstance(e.get("t_start_idx"), int) or isinstance(e.get("t_start_idx"), bool):
            raise EventLinkError("原始事件 %s 缺少整型 t_start_idx" % eid)
        raw_by_id[eid] = e

    cluster_by_id, cluster_group, owner = {}, {}, {}
    for group_name, group in (("kept", kept or []), ("rejected", rejected or [])):
        for c in group:
            cid = c.get("id")
            if not cid:
                raise EventLinkError("融合簇缺少 id（%s 组）" % group_name)
            if cid in cluster_by_id:
                if cluster_group[cid] != group_name:
                    raise EventLinkError("融合簇 id 在 kept 与 rejected 交叉: %s" % cid)
                raise EventLinkError("融合簇 id 重复: %s" % cid)
            members = c.get("members")
            if not members:
                raise EventLinkError("融合簇 %s 缺少 members 成员映射" % cid)
            for m in members:
                mid = m.get("id")
                if mid not in raw_by_id:
                    err = EventLinkError("融合簇 %s 成员 %s 无对应原始事件" % (cid, mid))
                    err.missing_id = mid
                    raise err
                if mid in owner:
                    raise EventLinkError("成员 id 重复出现: %s（簇 %s 与 %s）"
                                         % (mid, owner[mid], cid))
                owner[mid] = cid
            cluster_by_id[cid] = c
            cluster_group[cid] = group_name

    missing = [eid for eid in raw_by_id if eid not in owner]
    if missing:
        err = EventLinkError("原始事件无法映射到任何融合簇: %s" % ", ".join(missing))
        err.missing_id = missing[0]
        raise err
    return raw_by_id, cluster_by_id, owner


def export_events(segs, frames, raw_all, kept, rejected, fps):
    """纯函数：按事件 id / 帧索引生成 events / rejected_out，并回写段起点对齐后的 segments。

    规则（v4）：
      - 入口先做全局完整性校验（_validate_event_graph）：原始事件 id 唯一、簇 id 唯一、
        kept/rejected 不交叉、成员 id 唯一且完整覆盖 raw_all（含不命中倒地段的孤立事件）；
        任何缺口直接 EventLinkError（fail-closed），不做 t_start 浮点兜底。
      - 每个「倒地」子段独立算 f0_idx（段内首个 asp>=asp_wide 的帧，否则首帧）。
      - 原始事件按 t_start_idx 与各子段 f0_idx 的帧差唯一归属最近段：|差|/fps < 0.8
        （严格小于，保持旧语义；等号不命中；平局归较早段）。
      - 簇按 cluster.id 全局去重；kept 只进 events、rejected 只进 rejected。
      - 未命中任何子段的簇由兜底按 id 补出一次。
      - 无归属事件的子段输出形态规则事件（不做基于时间间隙的合并）。
    """
    work = [dict(x) for x in segs]
    if not fps or fps <= 0:
        raise EventLinkError("缺少有效 fps")

    # ---- 1) 入口全局完整性校验（无论事件是否命中倒地段都先执行） ----
    _, cluster_by_id, owner = _validate_event_graph(raw_all, kept, rejected)
    kept_ids = {c["id"] for c in (kept or [])}
    rejected_ids = {c["id"] for c in (rejected or [])}

    frame_by_idx = {}
    for pos, f in enumerate(frames or []):
        frame_by_idx[f.get("idx", pos)] = f

    # ---- 2) 每个倒地子段独立算 f0_idx ----
    downs = []
    for wi, seg in enumerate(work):
        if seg.get("label") != "倒地":
            continue
        si, ei = seg.get("start_idx"), seg.get("end_idx")
        if not isinstance(si, int) or not isinstance(ei, int):
            raise EventLinkError("倒地段缺少整型 start_idx/end_idx")
        seg_frames = [f for k, f in frame_by_idx.items() if si <= k <= ei]
        seg_frames.sort(key=lambda f: f.get("idx", 0))
        if not seg_frames:
            raise EventLinkError("倒地段 [%s,%s] 无逐帧数据" % (si, ei))
        f0 = seg_frames[0]
        for f in seg_frames:
            if (f.get("asp") or 0) >= fd.CFG["asp_wide"]:
                f0 = f
                break
        downs.append({"wi": wi, "seg": seg, "f0": f0, "f0_idx": f0.get("idx", si),
                      "frames": seg_frames, "hits": []})
        # 保持旧导出行为：倒地段起点对齐到形态首次翻转帧
        seg["start"] = f0["t"]

    # ---- 3) 原始事件唯一归属最近子段（帧差 / fps < 0.8，严格小于） ----
    for e in (raw_all or []):
        tx = e["t_start_idx"]
        best = None
        for di, d in enumerate(downs):
            diff = abs(tx - d["f0_idx"])
            if diff / float(fps) < HIT_SEC:
                key = (diff, d["f0_idx"], di)
                if best is None or key < best[0]:
                    best = (key, di)
        if best is not None:
            downs[best[1]]["hits"].append(e["id"])

    events, rejected_out = [], []
    emitted = set()

    def _item_for_cluster(cid, seg_frames):
        c = cluster_by_id[cid]
        t_ev = round(c["t_start"], 2)
        f_ev = min(seg_frames, key=lambda f: abs(f["t"] - t_ev)) if seg_frames else {}
        item = {"t": t_ev, "detail": "形态由高瘦翻转为矮胖并持续",
                "evidence": _evidence(f_ev), "route": c.get("routes", ""),
                "cluster": cid}
        if cid in rejected_ids:
            item.update(label="疑似跌倒", gate="否决", gate_note=_gate_note(c))
            rejected_out.append(item)
        else:
            item.update(label="跌倒", gate="通过", gate_note=_gate_note(c))
            events.append(item)

    for d in downs:
        cids = []
        for eid in d["hits"]:
            cid = owner[eid]
            if cid not in cids:
                cids.append(cid)
        if cids:
            for cid in cids:
                if cid in emitted:
                    continue
                emitted.add(cid)
                _item_for_cluster(cid, d["frames"])
        else:
            f0 = d["f0"]
            events.append({"t": round(f0["t"], 2),
                           "detail": "形态由高瘦翻转为矮胖并持续",
                           "evidence": _evidence(f0), "route": "形态规则",
                           "label": "跌倒", "gate": "未参与", "gate_note": "",
                           "cluster": None, "rule": "morphology"})

    # ---- 4) 兜底：未被任何倒地子段命中的簇按 id 补出一次 ----
    fallback = [c for c in (kept or [])] + [c for c in (rejected or [])]
    for c in fallback:
        cid = c["id"]
        if cid in emitted:
            continue
        emitted.add(cid)
        t_ev = round(c["t_start"], 2)
        item = {"t": t_ev, "route": c.get("routes", ""),
                "detail": "%s 路状态机触发" % c.get("routes", ""),
                "evidence": "髋部快速下坠且持续躺卧",
                "gate_note": _gate_note(c), "cluster": cid}
        if cid in rejected_ids:
            item.update(label="疑似跌倒", gate="否决")
            rejected_out.append(item)
        else:
            item.update(label="跌倒", gate="通过")
            events.append(item)

    events.sort(key=lambda x: x["t"])
    rejected_out.sort(key=lambda x: x["t"])
    return events, rejected_out, work

def run(path, outdir, cb=None):
    name = os.path.splitext(os.path.basename(path))[0]
    R = fd.detect(path, cb=cb)                 # A/B/C 三路 + 能量门控, 单一判定入口
    feats, rows, energy = R["feats"], R["rows"], R["energy"]
    fps, (W, H) = R["fps"], R["size"]
    ev_a, ev_b = R["ev_a"], R["ev_b"]
    kept, rejected = R["events"], R["rejected"]
    raw_a = np.array([f["aspect"] if f["ok"] else np.nan for f in feats], dtype=float)
    raw_hip = np.array([f["hip_y"] if f["ok"] else np.nan for f in feats], dtype=float)
    raw_ang = np.array([f["angle"] if f["ok"] else np.nan for f in feats], dtype=float)
    raw_b = np.array([r["aspect"] if r["ok"] else np.nan for r in rows], dtype=float)
    raw_cy = np.array([r["cy"] if r["ok"] else np.nan for r in rows], dtype=float)
    frames = label_states(feats, raw_a, raw_hip, raw_ang, rows, raw_b, raw_cy, fps, energy)
    frames = postprocess_states(frames, fps)
    segs = build_segments(frames, fps)

    raw_all = ev_a + ev_b
    try:
        events, rejected_out, segs = export_events(segs, frames, raw_all, kept, rejected, fps)
    except EventLinkError as e:
        # fail-closed：不创建、不覆盖任何导出 JSON；错误单独落盘并向上抛出
        log_link_error(e, video="videos/" + os.path.basename(path), name=name)
        raise

    data = {
        "video": "videos/" + os.path.basename(path),
        "name": name, "fps": round(fps, 2), "w": W, "h": H,
        "duration": round(len(frames) / fps, 2), "frames": len(frames),
        "segments": segs, "events": events, "rejected": rejected_out,
        "fall_count": len(events),
        "gate": {"enabled": fd.CFG["e_gate"], "mode": fd.CFG["e_mode"],
                 "ratio": fd.CFG["e_ratio"], "drop": fd.CFG["e_drop"],
                 "rejected": len(rejected_out)},
        "trace": frames,
    }
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"{name}.json")
    tmp = out + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    print(f"{name}: {len(frames)}帧, {len(segs)}段, 跌倒{data['fall_count']}次"
          f"(门控否决{len(rejected_out)}次) -> {out}")
    for s in segs:
        print(f"   {s['start']:5.2f}-{s['end']:5.2f}s  {s['label']}")
    return out

if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    for p in sys.argv[1:]:
        run(p, os.path.join(base, "output", "demo"))
