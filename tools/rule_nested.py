# -*- coding: utf-8 -*-
"""规则阈值的嵌套交叉验证（外层按视频分组，内层只在训练序列上选阈值）。

为什么需要它
------------
生产阈值（asp_wide=1.25、e_ratio=2.48、e_drop=0.235、门控 OR）是在 URFD 全量上网格搜索得到的，
而 13 组消融实验又在同一批数据上评估——**参数选择与评估数据重叠**，指标必然偏乐观。
本脚本把「选阈值」关进外层训练集里，用外层测试序列只评一次，给出一个诚实的估计。

设计
----
- 外层：StratifiedKFold(5)，按**视频序列**分组（同一段视频的帧不会同时出现在训练与测试）。
  URFD 元数据里没有演员 ID，因此**做不到 subject-level 划分**，本文只声称 sequence-level。
- 内层：在外层训练集上遍历候选网格，按代价函数选一组参数：
      cost = 10 × 漏检跌倒序列数 + 1 × 误报事件数
  系数 10:1 的理由是漏报的后果远重于一次误报（可被人工复核），并写进文档。
- 外层：固定内层选出的参数，在测试序列上评估一次，不做任何再调整。
- 判定逻辑仍然只调用 `fall_detect` 的生产函数：
  形态事件用 `rule_ablation.chain(..., gate="off")` 预计算（按 wide 缓存，避免重复搜索），
  门控用 `fall_detect.gate_events()`，指标用 `rule_ablation.score_times()`。

用法::

    python tools/rule_nested.py                # 5 折，打印每折选择与结果
    python tools/rule_nested.py --folds 5 --seed 42
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                    # noqa: E402
from sklearn.model_selection import StratifiedKFold   # noqa: E402

import fall_detect as fd                              # noqa: E402
import rule_ablation as A                             # noqa: E402
from dl import config as C                            # noqa: E402

GRID_WIDE = [1.15, 1.20, 1.25, 1.30, 1.35]
GRID_RATIO = [2.0, 2.48, 3.0]
GRID_DROP = [0.15, 0.235, 0.30]
GRID_MODE = ["or", "ratio", "drop", "and"]

C_MISS, C_FA = 10.0, 1.0          # 漏检一段跌倒 ≈ 10 次误报事件的代价


def candidates():
    out = []
    for w in GRID_WIDE:
        for r in GRID_RATIO:
            for d in GRID_DROP:
                for m in GRID_MODE:
                    out.append({"wide": w, "ratio": r, "drop": d, "mode": m})
    return out


def gate_times(fused, energy, fps, cy, p):
    """用生产门控函数在给定阈值下过滤事件，只返回保留事件的时刻。"""
    keep = (fd.CFG["e_gate"], fd.CFG["e_mode"], fd.CFG["e_ratio"], fd.CFG["e_drop"])
    fd.CFG["e_gate"], fd.CFG["e_mode"] = True, p["mode"]
    fd.CFG["e_ratio"], fd.CFG["e_drop"] = float(p["ratio"]), float(p["drop"])
    try:
        kept, _ = fd.gate_events(fused, energy, fps, cy)
    finally:
        (fd.CFG["e_gate"], fd.CFG["e_mode"],
         fd.CFG["e_ratio"], fd.CFG["e_drop"]) = keep
    return [e["t_start"] for e in kept]


def build_cache(data):
    """按 (序列, wide) 预计算形态融合事件；门控在评估时按参数现算。"""
    fused, meta = {}, {}
    for item in data:
        seq, energy = item["seq"], item["energy"]
        cy = [r["cy"] for r in seq["rows"]]
        meta[seq["name"]] = {"energy": energy, "fps": seq["fps"], "cy": cy}
        for w in GRID_WIDE:
            ev, _ = A.chain(seq, energy, mode="AB2", gate="off", wide=w)
            fused[(seq["name"], w)] = ev
    return fused, meta


def times_for(names, p, fused, meta, cache):
    out = {}
    for n in names:
        key = (n, p["wide"], p["ratio"], p["drop"], p["mode"])
        if key not in cache:
            cache[key] = gate_times(fused[(n, p["wide"])], meta[n]["energy"],
                                    meta[n]["fps"], meta[n]["cy"], p)
        out[n] = cache[key]
    return out


def score(subset, names, p, fused, meta, cache, gtf, gta):
    t = times_for(names, p, fused, meta, cache)
    return A.score_times([d for d in subset if d["seq"]["name"] in t], t, gtf, gta)


def cost_of(r):
    missed = r["fall_seqs"] - r["detected"]
    return C_MISS * missed + C_FA * r["fp_events"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "rule_nested.json"))
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    data, gtf, gta = A.load_all()
    issues, st = A.audit_dataset(data, gtf, gta)
    if issues:
        print("数据不完整，拒绝出结论（%d 项）：" % len(issues))
        for it in issues[:10]:
            print("  - " + it)
        return 3

    names = [d["seq"]["name"] for d in data]
    y = [1 if d["is_fall"] else 0 for d in data]
    idx = np.arange(len(data))
    print("序列 %d 条（跌倒 %d / ADL %d），候选 %d 组，%d 折，seed=%d"
          % (len(data), st["fall"], st["adl"], len(candidates()), args.folds, args.seed))

    fused, meta = build_cache(data)
    cache = {}
    cands = candidates()

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds, failures = [], []
    oof_times = {}
    for k, (tr, te) in enumerate(skf.split(idx, y), 1):
        tr_names = [names[i] for i in tr]
        te_names = [names[i] for i in te]
        tr_set = [data[i] for i in tr]

        best, best_r = None, None
        for p in cands:
            try:
                r = score(tr_set, tr_names, p, fused, meta, cache, gtf, gta)
            except Exception as exc:
                failures.append({"fold": k, "params": p, "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            c = cost_of(r)
            key = (c, -r["detected"], r["fp_events"])
            if best is None or key < best[0]:
                best = (key, p, r)
        if best is None:
            print("折 %d：内层没有任何候选成功，终止" % k)
            return 4

        p = best[1]
        te_set = [data[i] for i in te]
        r_te = score(te_set, te_names, p, fused, meta, cache, gtf, gta)
        oof_times.update(times_for(te_names, p, fused, meta, cache))
        folds.append({"fold": k, "n_train": len(tr_names), "n_test": len(te_names),
                      "chosen": p, "inner_cost": best[0][0], "inner": best[2],
                      "test": r_te})
        print("折 %d  选中 wide=%.2f ratio=%.2f drop=%.3f mode=%-5s | 内层 cost=%.0f | "
              "测试 检出 %d/%d  误报 %d/%d  事件 %d"
              % (k, p["wide"], p["ratio"], p["drop"], p["mode"], best[0][0],
                 r_te["detected"], r_te["fall_seqs"], r_te["fp_seqs"], r_te["adl_seqs"],
                 r_te["fp_events"]))

    oof = A.score_times(data, oof_times, gtf, gta)
    base = {"wide": 1.25, "ratio": 2.48, "drop": 0.235, "mode": "or"}
    r_base = score(data, names, base, fused, meta, cache, gtf, gta)

    det_rates = [f["test"]["detection_rate"] for f in folds]
    fp_rates = [f["test"]["fp_seq_rate"] for f in folds]
    summary = {
        "protocol": {
            "outer": "StratifiedKFold(%d, shuffle, seed=%d) 按视频序列分组；URFD 无演员 ID，"
                     "做不到 subject-level 划分" % (args.folds, args.seed),
            "inner": "仅在外层训练序列上搜索；固定 wide/ratio/drop/mode 四个参数",
            "objective": "cost = %.0f × 漏检跌倒序列 + %.0f × 误报事件" % (C_MISS, C_FA),
            "grid": {"wide": GRID_WIDE, "ratio": GRID_RATIO, "drop": GRID_DROP, "mode": GRID_MODE},
            "criterion": "事件落在 [GT-1.0s, GT+2.0s] 记为检出；ADL 任意事件计误报",
        },
        "complete": len(failures) == 0,
        "n_sequences": len(data), "folds": folds, "failures": failures,
        "oof": oof, "baseline_in_sample": r_base,
        "variability": {"detection_rate": [round(min(det_rates), 3), round(max(det_rates), 3)],
                        "fp_seq_rate": [round(min(fp_rates), 3), round(max(fp_rates), 3)]},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n折间波动：检出 %.3f ~ %.3f，ADL 误报序列比例 %.3f ~ %.3f"
          % (min(det_rates), max(det_rates), min(fp_rates), max(fp_rates)))
    print("外层合并（out-of-fold，阈值由各折训练集独立选出）：")
    print("  检出 %d/%d (%.1f%%)  ADL 误报 %d/%d (%.1f%%)  误报事件 %d  延迟中位 %s s"
          % (oof["detected"], oof["fall_seqs"], oof["detection_rate"] * 100,
             oof["fp_seqs"], oof["adl_seqs"], oof["fp_seq_rate"] * 100,
             oof["fp_events"], oof["median_lag_s"]))
    print("生产固定阈值（同一批数据，参数曾在其上搜索，属乐观参照）：")
    print("  检出 %d/%d (%.1f%%)  ADL 误报 %d/%d (%.1f%%)  误报事件 %d"
          % (r_base["detected"], r_base["fall_seqs"], r_base["detection_rate"] * 100,
             r_base["fp_seqs"], r_base["adl_seqs"], r_base["fp_seq_rate"] * 100,
             r_base["fp_events"]))
    print("写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
