# -*- coding: utf-8 -*-
"""规则系统的模块消融（URFD 70 段全量）。

用途
----
回答一个面试里必被追问的问题：**五级判定链里每一级到底有没有用？**

做法
----
复用 URFD 已缓存的逐帧中间量（A 路关键点几何、B 路前景框、帧差能量），
调用 `fall_detect` 里**生产代码的判定函数**（`detect_falls_a` / `detect_falls_b` /
`detect_falls_b_soft` / `fuse_events` / `gate_events`），逐配置重算事件，
再与官方逐帧标注对齐。**不重跑 MediaPipe**，所以整表秒级完成。

口径（与 docs/energy_gate.md 一致）
----
- 检出：跌倒序列中存在事件落在 `[GT 躺地时刻 - 1.0s, +2.0s]`
- 误报：ADL 序列中出现任意事件；跌倒序列中落在上述窗口之外的事件也计入
- 只统计缓存齐全的序列（默认 30 段跌倒 + 40 段 ADL = 70 段）

不能替代的部分
----
本脚本走的是「缓存特征 + 生产判定函数」路径。**端到端重跑整段视频**
（MediaPipe + MOG2 + 帧差）的结果由 `fall_detect.detect()` 给出，
两者一致性见 `docs/energy_gate.md` 第 4 节。

用法::

    python tools/rule_ablation.py                 # 打印表格 + 写 output/rule_ablation.json
    python tools/rule_ablation.py --json-only
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                    # noqa: E402

import fall_detect as fd                              # noqa: E402
from dl import config as C                            # noqa: E402

CACHE = os.path.join(C.URFD, "cache")
ENERGY = os.path.join(CACHE, "energy")
WIN_EARLY, WIN_LATE = 1.0, 2.0


# ---------------------------------------------------------------- 标注与缓存
def load_gt(path):
    """{序列名: {帧号(1 基): 标签}}，1=躺地 / 0=过渡 / -1=非躺卧。"""
    import csv
    gt = {}
    with io.open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 3:
                gt.setdefault(row[0], {})[int(row[1])] = int(row[2])
    return gt


def _nan(v):
    return float("nan") if v is None else float(v)


def load_seq(name):
    """读一条序列的缓存几何量；缺文件返回 None。"""
    p = os.path.join(CACHE, name + ".json")
    if not os.path.isfile(p):
        return None
    with io.open(p, encoding="utf-8") as f:
        d = json.load(f)
    feats = [{"ok": x["ok"], "aspect": _nan(x["aspect"]),
              "hip_y": _nan(x["hip_y"]), "angle": _nan(x["angle"])} for x in d["feats"]]
    rows = [{"t": _nan(r["t"]), "aspect": _nan(r["aspect"]), "cy": _nan(r["cy"]),
             "box": tuple(r["box"]) if r["box"] else None, "ok": r["ok"]} for r in d["rows"]]
    return {"name": name, "fps": float(d["fps"]), "fps_b": float(d.get("fps_b") or d["fps"]),
            "feats": feats, "rows": rows}


def load_energy(name):
    p = os.path.join(ENERGY, name + ".json")
    if not os.path.isfile(p):
        return None
    with io.open(p, encoding="utf-8") as f:
        return [float(x) for x in json.load(f)["e"]]


# ---------------------------------------------------------------- 判定链（可消融）
def chain(seq, energy, mode="AB2", gate="or", persist=True,
          no_tall=False, no_rise=False):
    """按配置跑一遍规则链，返回 (保留事件, 否决事件)。

    no_tall / no_rise 用来单独关掉「因果前置证据」的两个分支：
        has_tall —— 翻转前 1.5s 内出现过直立形态（高大宽比）
        ref_ok   —— 翻转后参考量（髋部 y / 质心 y）比翻转前更低（下沉）
    这两个证据是「已经躺着」与「刚刚倒下」的分界线。
    """
    # 记下原始参数，消融期间临时改动，退出时必须还原（否则后续配置会被污染）
    orig_lie, orig_wide = fd.CFG["lie_frames"], fd.CFG["b_wide_frames"]
    if not persist:
        fd.CFG["lie_frames"] = fd.CFG["b_wide_frames"] = 1

    orig = fd._aspect_run_events
    if no_tall or no_rise:
        def _patched(asp, ok_mask, ref, fps, wide_thr, tall_thr, need_frames, ref_rise,
                    pre_sec=1.5, ref_mode="hip"):
            return orig(asp, ok_mask, ref, fps, wide_thr,
                        (-1e9 if no_tall else tall_thr), need_frames,
                        (1e9 if no_rise else ref_rise),
                        pre_sec=pre_sec, ref_mode=ref_mode)
        fd._aspect_run_events = _patched

    try:
        ev_a = fd.detect_falls_a(seq["feats"], seq["fps"])[0] if "A" in mode else []
        ev_b = fd.detect_falls_b(seq["rows"], seq["fps_b"])[0] if "B" in mode else []
        if mode == "B2":
            ev_b2 = fd.detect_falls_b_soft(seq["rows"], seq["fps_b"])
            ev_b = ev_b2
        elif mode == "AB2" and not ev_a and not ev_b:
            ev_b = fd.detect_falls_b_soft(seq["rows"], seq["fps_b"])
        fused = fd.fuse_events(ev_a, ev_b)
        if gate == "off":
            return fused, []
        keep_gate = fd.CFG["e_gate"], fd.CFG["e_mode"]
        fd.CFG["e_gate"], fd.CFG["e_mode"] = True, gate
        cy = [r["cy"] for r in seq["rows"]]
        try:
            kept, dropped = fd.gate_events(fused, energy or [], seq["fps"], cy)
        finally:
            fd.CFG["e_gate"], fd.CFG["e_mode"] = keep_gate
        return kept, dropped
    finally:
        fd._aspect_run_events = orig
        fd.CFG["lie_frames"], fd.CFG["b_wide_frames"] = orig_lie, orig_wide


def evaluate(cfg, data, gtf, gta):
    det = nfall = fp_seq = nadl = fp_ev = rej = 0
    miss, lags = [], []
    for item in data:
        seq, energy, is_fall = item["seq"], item["energy"], item["is_fall"]
        try:
            kept, dropped = chain(seq, energy, **cfg)
        except Exception as exc:                        # 单条序列失败不该毁掉整表
            print("  !! %s 失败：%s: %s" % (seq["name"], type(exc).__name__, exc))
            continue
        times = [e["t_start"] for e in kept]
        rej += len(dropped)
        gt = (gtf if is_fall else gta).get(seq["name"].replace("-cam0", ""), {})
        pos = sorted(f for f, lab in gt.items() if lab == 1)
        t_on = (pos[0] - 1) / seq["fps"] if pos else None
        if is_fall:
            nfall += 1
            hit = [t for t in times if t_on is not None and t_on - WIN_EARLY <= t <= t_on + WIN_LATE]
            if hit:
                det += 1
                lags.append(min(hit, key=lambda t: abs(t - t_on)) - t_on)
            else:
                miss.append(seq["name"])
            fp_ev += len(times) - len(hit)
        else:
            nadl += 1
            if times:
                fp_seq += 1
            fp_ev += len(times)
    return {"detected": det, "fall_seqs": nfall, "detection_rate": det / max(1, nfall),
            "fp_seqs": fp_seq, "adl_seqs": nadl, "fp_seq_rate": fp_seq / max(1, nadl),
            "fp_events": fp_ev, "gate_rejected": rej,
            "median_lag_s": round(float(np.median(lags)), 3) if lags else None,
            "missed": miss}


CONFIGS = [
    ("① A 路单跑（仅姿态几何）", dict(mode="A", gate="off")),
    ("② B 路单跑（仅前景框）", dict(mode="B", gate="off")),
    ("③ B2 兜底单跑（边缘形态）", dict(mode="B2", gate="off")),
    ("④ A+B 双路融合", dict(mode="AB", gate="off")),
    ("⑤ A+B+B2 兜底（门控前）", dict(mode="AB2", gate="off")),
    ("⑥ 全链 · 门控 ratio OR drop（现行）", dict(mode="AB2", gate="or")),
    ("⑦ 全链 · 门控仅 ratio≥2.48", dict(mode="AB2", gate="ratio")),
    ("⑧ 全链 · 门控仅 drop≥0.235", dict(mode="AB2", gate="drop")),
    ("⑨ 全链 · 门控 ratio AND drop", dict(mode="AB2", gate="and")),
    ("⑩ 去掉持续帧要求（lie/wide=1，含门控）", dict(mode="AB2", gate="or", persist=False)),
    ("⑪ 去掉「曾直立」前置（含门控）", dict(mode="AB2", gate="or", no_tall=True)),
    ("⑫ 去掉「下沉」证据（含门控）", dict(mode="AB2", gate="or", no_rise=True)),
    ("⑬ 两类前置证据都去掉（含门控）", dict(mode="AB2", gate="or", no_tall=True, no_rise=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-only", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "rule_ablation.json"))
    args = ap.parse_args()

    gtf = load_gt(C.FALL_CSV) if os.path.isfile(C.FALL_CSV) else {}
    gta = load_gt(C.ADL_CSV) if os.path.isfile(C.ADL_CSV) else {}
    if not gtf or not gta:
        print("找不到 URFD 官方标注（%s）。设 FALL_URFD 指向数据集根目录。" % C.RAW_DIR)
        return 2

    data = []
    for i in range(1, 31):
        n = "fall-%02d-cam0" % i
        s = load_seq(n)
        if s:
            data.append({"seq": s, "energy": load_energy(n), "is_fall": True})
    for i in range(1, 41):
        n = "adl-%02d-cam0" % i
        s = load_seq(n)
        if s:
            data.append({"seq": s, "energy": load_energy(n), "is_fall": False})

    print("序列 %d 条（跌倒 %d / ADL %d），缓存目录 %s"
          % (len(data), sum(1 for d in data if d["is_fall"]),
             sum(1 for d in data if not d["is_fall"]), CACHE))

    rows = []
    for label, cfg in CONFIGS:
        r = evaluate(cfg, data, gtf, gta)
        r.update({"config": label, "params": cfg})
        rows.append(r)
        if not args.json_only:
            print("%-34s 检出 %2d/%2d (%5.1f%%)  ADL 误报 %2d/%2d (%5.1f%%)  误报事件 %2d  否决 %2d"
                  % (label, r["detected"], r["fall_seqs"], r["detection_rate"] * 100,
                     r["fp_seqs"], r["adl_seqs"], r["fp_seq_rate"] * 100,
                     r["fp_events"], r["gate_rejected"]))

    payload = {"generated_by": "tools/rule_ablation.py",
               "dataset": "URFD cam0 (30 fall + 40 ADL), cached geometry+energy",
               "criterion": "event in [GT-1.0s, GT+2.0s]; ADL 任意事件计误报",
               "n_sequences": len(data), "results": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\n写入 %s" % args.out)

    base = rows[4]          # ⑤ 门控前（A+B+B2）
    print("\n以「⑤ 门控前」为基准的增量（负值=变少）：")
    for r in rows[5:]:
        print("  %-34s 误报事件 %+3d  检出 %+d" %
              (r["config"], r["fp_events"] - base["fp_events"], r["detected"] - base["detected"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
