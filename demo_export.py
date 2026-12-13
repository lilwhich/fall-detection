# -*- coding: utf-8 -*-
"""
演示数据导出：逐帧动作标签 + 分段 + 事件，供 demo.html 前端使用。
用法: python demo_export.py videos/1.mp4 videos/2.mp4
输出: output/demo/<名称>.json
"""
import sys, os, json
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
        # 形态融合: 取两路较大值, 避免姿态模型在躺卧帧"幻觉"成立姿
        cand = [x for x in (asp_a[i] if a_ok else np.nan, eb) if not np.isnan(x)]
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
    """时序平滑: 5帧多数表决 + 倒地迟滞(需连续6帧形态回落才退出), 消除单帧抖动。"""
    order = ["静止", "站立/行走", "倾斜", "下坠", "倒地"]
    lab = [order.index(f["state"]) if f["state"] in order else 0 for f in frames]
    n = len(lab)
    sm = []
    for i in range(n):
        w = lab[max(0, i - 2):min(n, i + 3)]
        counts = {v: w.count(v) for v in set(w)}
        # 倒地优先级最高(一旦出现即保留多数地位), 其余取出现次数最多
        best = max(counts.items(), key=lambda kv: (kv[0] == LAB_DOWN, kv[1]))[0]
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
    segs, cur = [], None
    for f in frames:
        if cur is None or f["state"] != cur["label"]:
            if cur and (cur["end"] - cur["start"]) >= min_dur - 1e-6:
                segs.append(cur)
            cur = {"label": f["state"], "start": f["t"], "end": f["t"]}
        else:
            cur["end"] = f["t"]
    if cur and (cur["end"] - cur["start"]) >= min_dur - 1e-6:
        segs.append(cur)
    # 短碎片并入前一段，避免时间轴太碎
    merged = []
    for s in segs:
        if merged and (s["end"] - s["start"]) < min_dur:
            merged[-1]["end"] = s["end"]
        else:
            merged.append(dict(s))
    return merged


def run(path, outdir, cb=None):
    name = os.path.splitext(os.path.basename(path))[0]
    R = fd.detect(path, cb=cb)                 # A/B/C 三路 + 能量门控, 单一判定入口
    feats, rows, energy = R["feats"], R["rows"], R["energy"]
    fps, (W, H) = R["fps"], R["size"]
    ev_a, ev_b = R["ev_a"], R["ev_b"]
    kept, rejected = R["events"], R["rejected"]
    # 标签必须用"原始未填充"特征, 否则 NaN(无目标)会被插值成有效值
    raw_a = np.array([f["aspect"] if f["ok"] else np.nan for f in feats], dtype=float)
    raw_hip = np.array([f["hip_y"] if f["ok"] else np.nan for f in feats], dtype=float)
    raw_ang = np.array([f["angle"] if f["ok"] else np.nan for f in feats], dtype=float)
    raw_b = np.array([r["aspect"] if r["ok"] else np.nan for r in rows], dtype=float)
    raw_cy = np.array([r["cy"] if r["ok"] else np.nan for r in rows], dtype=float)
    frames = label_states(feats, raw_a, raw_hip, raw_ang, rows, raw_b, raw_cy, fps, energy)
    frames = postprocess_states(frames, fps)
    segs = build_segments(frames, fps)

    def gate_note(ev):
        """把门控证据写成人话, 供事件日志展示。"""
        if not ev or "energy" not in ev:
            return ""
        en = ev["energy"]
        return "能量峰值比 %s，质心下沉 %s" % (
            "—" if en.get("ratio") is None else "%.2f" % en["ratio"],
            "—" if en.get("drop") is None else "%.3f" % en["drop"])

    def find(lst, t):
        return next((x for x in lst if abs(x["t_start"] - t) < 1e-6), None)

    # 关键事件：每个"倒地"段的起点视作跌倒完成；与双路检测器的触发点对齐
    events, rejected_out = [], []
    raw_all = ev_a + ev_b
    for s in segs:
        if s["label"] != "倒地":
            continue
        seg_frames = [f for f in frames if s["start"] - 1e-6 <= f["t"] <= s["end"] + 1e-6]
        cross = [f for f in seg_frames if (f["asp"] or 0) >= fd.CFG["asp_wide"]]
        f0 = cross[0] if cross else (seg_frames[0] if seg_frames else {})
        # 事件时刻以双路检测器的官方触发点为准(与报告一致), 段起点仍用形态翻转帧
        dets = [e for e in raw_all if abs(e["t_start"] - (f0.get("t", 0))) < 0.8]
        det = min(dets, key=lambda e: abs(e["t_start"] - f0.get("t", 0))) if dets else None
        t_ev = det["t_start"] if det else f0.get("t", s["start"])
        f_ev = min(seg_frames, key=lambda f: abs(f["t"] - t_ev)) if seg_frames else f0
        if f0:
            s["start"] = f0["t"]          # 段起点对齐到形态首次翻转帧
        evidence = []
        if f_ev.get("asp"):
            evidence.append(f"宽高比 {f_ev['asp']}")
        if f_ev.get("hip") is not None:
            evidence.append(f"髋部高度 {f_ev['hip']}")
        if f_ev.get("ang") is not None:
            evidence.append(f"躯干角 {f_ev['ang']}°")
        item = {"t": round(t_ev, 2), "detail": "形态由高瘦翻转为矮胖并持续",
                "evidence": "，".join(evidence) or "前景形态翻转",
                "route": det["route"] if det else "形态规则"}
        k = find(kept, det["t_start"]) if det else None
        r = find(rejected, det["t_start"]) if det else None
        if r is not None and k is None:
            item.update(label="疑似倒地", gate="否决", gate_note=gate_note(r))
            rejected_out.append(item)
        else:
            item.update(label="跌倒", gate="通过" if k else "未参与",
                        gate_note=gate_note(k))
            events.append(item)

    # 未被"倒地"段覆盖的检测事件(仍要交代清楚, 不能凭空消失)
    for ev in kept + rejected:
        if any(abs(ev["t_start"] - x["t"]) < 1.2 for x in events + rejected_out):
            continue
        item = {"t": round(ev["t_start"], 2), "route": ev["routes"],
                "detail": f"{ev['routes']} 路状态机触发",
                "evidence": "髋部快速下坠且持续躺卧",
                "gate_note": gate_note(ev)}
        if ev in kept:
            item.update(label="跌倒", gate="通过")
            events.append(item)
        else:
            item.update(label="疑似倒地", gate="否决")
            rejected_out.append(item)
    # 同一检测事件可能被相邻两个「倒地」段各匹配一次（段被短暂站起打断时会这样），
    # 按时刻去重保留首条，否则页面会把 1 次跌倒显示成 2 次。0.2s 内不可能有两次独立跌倒。
    def dedup(items):
        out = []
        for it in items:
            if any(abs(it["t"] - u["t"]) < 0.2 for u in out):
                continue
            out.append(it)
        return out

    events = dedup(events)
    rejected_out = dedup(rejected_out)
    events.sort(key=lambda x: x["t"])
    rejected_out.sort(key=lambda x: x["t"])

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
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"{name}: {len(frames)}帧, {len(segs)}段, 跌倒{data['fall_count']}次"
          f"(门控否决{len(rejected_out)}次) -> {out}")
    for s in segs:
        print(f"   {s['start']:5.2f}-{s['end']:5.2f}s  {s['label']}")
    return out


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    for p in sys.argv[1:]:
        run(p, os.path.join(base, "output", "demo"))
