# -*- coding: utf-8 -*-
"""汇总多次运行的 metrics.json，输出统一的对比表（Markdown + CSV）。

用法::

    python -m dl.compare                 # 列出 dl_out 下所有已完成运行
    python -m dl.compare --tag full2s    # 只看某个 tag
    python -m dl.compare --win 2.0 --stride 0.25
"""
import argparse
import csv
import glob
import io
import json
import os
import sys

from . import config as C


def load_runs(tag=None, win=None, stride=None):
    runs = []
    for d in sorted(glob.glob(os.path.join(C.OUT_DIR, "*"))):
        mp = os.path.join(d, "metrics.json")
        if not os.path.isfile(mp):
            continue
        with io.open(mp, encoding="utf-8") as f:
            m = json.load(f)
        cfg = m.get("config", {})
        if tag and tag not in os.path.basename(d):
            continue
        if win is not None and abs(float(cfg.get("win", 0)) - win) > 1e-6:
            continue
        if stride is not None and abs(float(cfg.get("stride", 0)) - stride) > 1e-6:
            continue
        runs.append((os.path.basename(d), m))
    return runs


def row(name, m):
    o = m["overall"]
    ev = m["event_level"]
    ci = m["macro_f1_ci95"]
    return {
        "run": name.split("_", 2)[-1],
        "model": m["config"]["model"],
        "win": m["config"]["win"], "stride": m["config"]["stride"],
        "windows": m["windows"],
        "macro_f1": round(o["macro_f1"], 4),
        "ci_lo": round(ci[0], 4), "ci_hi": round(ci[1], 4),
        "acc": round(o["accuracy"], 4),
        "fall_p": round(o["fall_precision"], 4), "fall_r": round(o["fall_recall"], 4),
        "fall_f1": round(o["fall_f1"], 4),
        "lying_to_fall": round(o["lying_false_fall_rate"], 4),
        "detected": "%d/%d" % (ev["detected"], ev["fall_sequences"]),
        "false_events": ev["false_events"],
        "adl_minutes": round(ev["adl_hours"] * 60, 2),
        "latency_s": ev["median_latency_s"],
        "params": m["params"],
        "ms_per_window": m["inference_ms_per_window"],
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--win", type=float, default=None)
    ap.add_argument("--stride", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = load_runs(args.tag, args.win, args.stride)
    if not runs:
        print("没有找到已完成的运行（缺 metrics.json）")
        return 1

    rows = [row(n, m) for n, m in runs]
    cols = list(rows[0].keys())

    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")

    out = args.out or os.path.join(C.OUT_DIR, "compare.csv")
    with io.open(out, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print("\n已写入 %s（%d 次运行）" % (out, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
