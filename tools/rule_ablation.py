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
          no_tall=False, no_rise=False, wide=None, ratio=None, drop=None):
    """按配置跑一遍规则链，返回 (保留事件, 否决事件)。

    no_tall / no_rise 用来单独关掉「因果前置证据」的两个分支：
        has_tall —— 翻转前 1.5s 内出现过直立形态（高大宽比）
        ref_ok   —— 翻转后参考量（髋部 y / 质心 y）比翻转前更低（下沉）
    这两个证据是「已经躺着」与「刚刚倒下」的分界线。

    wide / ratio / drop 只做**参数覆盖**（供嵌套验证搜索阈值用），不改变判定逻辑：
    仍然调用 fall_detect 的生产函数，只在调用期间替换 CFG 里的三个标量。
    """
    # 记下原始参数，消融期间临时改动，退出时必须还原（否则后续配置会被污染）
    orig = (fd.CFG["lie_frames"], fd.CFG["b_wide_frames"],
            fd.CFG["asp_wide"], fd.CFG["b_wide"], fd.CFG["e_ratio"], fd.CFG["e_drop"])
    if not persist:
        fd.CFG["lie_frames"] = fd.CFG["b_wide_frames"] = 1
    if wide is not None:
        fd.CFG["asp_wide"] = fd.CFG["b_wide"] = float(wide)
    if ratio is not None:
        fd.CFG["e_ratio"] = float(ratio)
    if drop is not None:
        fd.CFG["e_drop"] = float(drop)

    orig_run = fd._aspect_run_events
    if no_tall or no_rise:
        def _patched(asp, ok_mask, ref, fps, wide_thr, tall_thr, need_frames, ref_rise,
                    pre_sec=1.5, ref_mode="hip"):
            return orig_run(asp, ok_mask, ref, fps, wide_thr,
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
        fd._aspect_run_events = orig_run
        (fd.CFG["lie_frames"], fd.CFG["b_wide_frames"], fd.CFG["asp_wide"],
         fd.CFG["b_wide"], fd.CFG["e_ratio"], fd.CFG["e_drop"]) = orig


def score_times(data, times_by_name, gtf, gta):
    """把「每条序列的事件时刻」折算成事件级指标（唯一实现，供消融与嵌套验证共用）。

    误报事件拆为 adl_fp_events（ADL 序列上的全部事件）与 fall_extra_events（跌倒序列
    命中窗口外的额外事件）两列，fp_events 为两者之和（与 dl/evaluate.py 同口径）。
    """
    det = nfall = fp_seq = nadl = adl_fp_ev = fall_extra_ev = 0
    miss, lags = [], []
    for item in data:
        seq, is_fall = item["seq"], item["is_fall"]
        times = times_by_name.get(seq["name"], [])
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
            fall_extra_ev += len(times) - len(hit)
        else:
            nadl += 1
            if times:
                fp_seq += 1
            adl_fp_ev += len(times)
    fp_ev = adl_fp_ev + fall_extra_ev
    return {"detected": det, "fall_seqs": nfall, "detection_rate": det / max(1, nfall),
            "fp_seqs": fp_seq, "adl_seqs": nadl, "fp_seq_rate": fp_seq / max(1, nadl),
            "fp_events": fp_ev, "adl_fp_events": adl_fp_ev, "fall_extra_events": fall_extra_ev,
            "median_lag_s": round(float(np.median(lags)), 3) if lags else None,
            "missed": miss}


def evaluate(cfg, data, gtf, gta):
    """在一个序列集合上评估一组配置。

    失败**不再静默跳过**：每条失败都记 (序列名, 配置, 异常)，分母保持真实——
    调用方据此判断这份结果能不能当正式结论用。
    """
    times_by_name, failures, rej = {}, [], 0
    for item in data:
        seq, energy = item["seq"], item["energy"]
        try:
            kept, dropped = chain(seq, energy, **cfg)
        except Exception as exc:
            failures.append({"seq": seq["name"], "config": json.dumps(cfg, ensure_ascii=False),
                             "error": "%s: %s" % (type(exc).__name__, exc),
                             "is_fall": bool(item["is_fall"])})
            continue
        times_by_name[seq["name"]] = [e["t_start"] for e in kept]
        rej += len(dropped)
    r = score_times(data, times_by_name, gtf, gta)
    r.update({"gate_rejected": rej, "n_evaluated": len(times_by_name),
              "n_failed": len(failures), "failures": failures})
    return r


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

EXPECT_FALL, EXPECT_ADL = 30, 40
MAX_ENERGY_DRIFT = 0.10        # 能量序列与前景序列帧数允许的相对偏差


def load_all():
    """读取 70 段缓存（几何 + 能量）。缺失的序列不会出现在返回值里，由 audit_dataset 报出。"""
    gtf = load_gt(C.FALL_CSV) if os.path.isfile(C.FALL_CSV) else {}
    gta = load_gt(C.ADL_CSV) if os.path.isfile(C.ADL_CSV) else {}
    data = []
    for i in range(1, EXPECT_FALL + 1):
        n = "fall-%02d-cam0" % i
        s = load_seq(n)
        if s:
            data.append({"seq": s, "energy": load_energy(n), "is_fall": True})
    for i in range(1, EXPECT_ADL + 1):
        n = "adl-%02d-cam0" % i
        s = load_seq(n)
        if s:
            data.append({"seq": s, "energy": load_energy(n), "is_fall": False})
    return data, gtf, gta


def audit_dataset(data, gtf, gta):
    """完整性与一致性检查。返回 (issues, stats)。issues 非空即不允许出正式结论。"""
    issues = []
    names = {d["seq"]["name"] for d in data}
    for i in range(1, EXPECT_FALL + 1):
        n = "fall-%02d-cam0" % i
        if n not in names:
            issues.append("缺少序列 %s（关键点或几何缓存缺失）" % n)
    for i in range(1, EXPECT_ADL + 1):
        n = "adl-%02d-cam0" % i
        if n not in names:
            issues.append("缺少序列 %s（关键点或几何缓存缺失）" % n)

    for d in data:
        seq, energy, is_fall = d["seq"], d["energy"], d["is_fall"]
        name = seq["name"]
        if energy is None:
            issues.append("%s：能量缓存缺失（cache/energy/%s.json）" % (name, name))
            continue
        n_feat, n_rows, n_en = len(seq["feats"]), len(seq["rows"]), len(energy)
        if n_feat == 0 or n_rows == 0:
            issues.append("%s：几何序列为空（feats=%d, rows=%d）" % (name, n_feat, n_rows))
        if n_feat != n_rows:
            issues.append("%s：关键点帧数 %d 与前景帧数 %d 不一致" % (name, n_feat, n_rows))
        if n_en == 0:
            issues.append("%s：能量序列为空" % name)
        elif abs(n_en - n_rows) > max(5, MAX_ENERGY_DRIFT * n_rows):
            issues.append("%s：能量帧数 %d 与前景帧数 %d 偏差过大" % (name, n_en, n_rows))
        for key in ("fps", "fps_b"):
            v = float(seq.get(key) or 0)
            if not (1.0 <= v <= 120.0):
                issues.append("%s：%s=%.2f 越界" % (name, key, v))
        gt = (gtf if is_fall else gta).get(name.replace("-cam0", ""), {})
        if not gt:
            issues.append("%s：官方标注为空（%s）" % (name, "falls" if is_fall else "adls"))
        elif is_fall and not any(lab == 1 for lab in gt.values()):
            issues.append("%s：跌倒序列的标注里没有躺地帧（标签 == 1）" % name)

    stats = {"fall": sum(1 for d in data if d["is_fall"]),
             "adl": sum(1 for d in data if not d["is_fall"])}
    return issues, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-only", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "rule_ablation.json"))
    ap.add_argument("--allow-partial", action="store_true",
                    help="数据不完整时也输出表格（会标 complete=false；默认拒绝）")
    args = ap.parse_args()

    data, gtf, gta = load_all()
    if not gtf or not gta:
        print("找不到 URFD 官方标注（%s）。设 FALL_URFD 指向数据集根目录。" % C.RAW_DIR)
        return 2

    issues, st = audit_dataset(data, gtf, gta)
    print("序列 %d 条（跌倒 %d / ADL %d），缓存目录 %s" % (len(data), st["fall"], st["adl"], CACHE))
    if issues:
        print("")
        print("!! 数据完整性/一致性检查未通过（%d 项）：" % len(issues))
        for it in issues[:20]:
            print("   - " + it)
        if len(issues) > 20:
            print("   ... 其余 %d 项见 JSON" % (len(issues) - 20))
        print("")
        print("期望 %d 段跌倒 + %d 段 ADL；当前 %d + %d。"
              % (EXPECT_FALL, EXPECT_ADL, st["fall"], st["adl"]))
        if not args.allow_partial:
            out = args.out.replace(".json", ".partial.json")
            payload = {"generated_by": "tools/rule_ablation.py", "complete": False,
                       "reason": "数据不完整或缓存不一致，未生成正式结论",
                       "expected": {"fall": EXPECT_FALL, "adl": EXPECT_ADL},
                       "actual": st, "issues": issues}
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with io.open(out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print("")
            print("未生成正式实验结论（写入 %s）。补齐数据后再跑。" % out)
            return 3

    rows, all_failures = [], []
    for label, cfg in CONFIGS:
        r = evaluate(cfg, data, gtf, gta)
        r.update({"config": label, "params": cfg})
        rows.append(r)
        all_failures += r["failures"]
        if not args.json_only:
            flag = "" if not r["n_failed"] else "  [失败 %d]" % r["n_failed"]
            print("%-34s 检出 %2d/%2d (%5.1f%%)  ADL 误报 %2d/%2d (%5.1f%%)  误报事件 %2d  否决 %2d%s"
                  % (label, r["detected"], r["fall_seqs"], r["detection_rate"] * 100,
                     r["fp_seqs"], r["adl_seqs"], r["fp_seq_rate"] * 100,
                     r["fp_events"], r["gate_rejected"], flag))

    if all_failures:
        print("")
        print("!! 有 %d 次序列计算失败，本次结果**不作正式结论**：" % len(all_failures))
        for f in all_failures[:10]:
            print("   - %s (%s): %s" % (f["seq"], f["config"], f["error"]))
        out = args.out.replace(".json", ".partial.json")
        payload = {"generated_by": "tools/rule_ablation.py", "complete": False,
                   "reason": "存在序列计算失败", "failures": all_failures,
                   "n_sequences": len(data), "actual": st, "results": rows}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with io.open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("")
        print("写入 %s（partial，不可引用）" % out)
        return 4

    payload = {"generated_by": "tools/rule_ablation.py", "complete": True,
               "dataset": "URFD cam0 (30 fall + 40 ADL), cached geometry+energy",
               "criterion": "event in [GT-1.0s, GT+2.0s]; ADL 任意事件计误报",
               "n_sequences": len(data),
               "denominators": {"fall": rows[0]["fall_seqs"], "adl": rows[0]["adl_seqs"]},
               "results": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("")
    print("写入 %s（complete=true，分母 fall=%d / adl=%d，失败 0）"
          % (args.out, rows[0]["fall_seqs"], rows[0]["adl_seqs"]))

    base = rows[4]          # ⑤ 门控前（A+B+B2）
    print("")
    print("以「⑤ 门控前」为基准的增量（负值=变少）：")
    for r in rows[5:]:
        print("  %-34s 误报事件 %+3d  检出 %+d" %
              (r["config"], r["fp_events"] - base["fp_events"], r["detected"] - base["detected"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
