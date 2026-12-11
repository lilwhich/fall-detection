# -*- coding: utf-8 -*-
"""汇总所有真实实验指标 → acceptance/experiments_archive.json。

只读取实际存在的 metrics.json，不做任何估算或补全；找不到的记录直接跳过。
每条记录都带 `cv` 与 `source`，让页面能区分：

    nested  → 内层验证选轮、外层只测一次（**可信口径**）
    outer   → 旧口径，外层测试折参与早停（指标偏乐观）

用法::

    python -m dl.build_experiments_archive
    python -m dl.build_experiments_archive --extra C:/Users/x/fall_datasets/urfd/dl_out
"""
import argparse
import glob
import io
import json
import os
import sys
import time

from . import config as C

# 仓库内两套权重集（10 段验收子集训练）
REPO_SETS = [
    ("models_nested", "验收子集 10 段", "nested"),
    ("models", "验收子集 10 段", "outer"),
]


def _pick(m, extra=""):
    """从 metrics.json 抽出页面需要的字段。"""
    cfg = m.get("config") or {}
    o = m.get("overall") or {}
    ev = m.get("event_level") or {}
    ci = m.get("macro_f1_ci95") or [None, None]
    pc = o.get("per_class") or {}
    return {
        "model": cfg.get("model"),
        "cv": cfg.get("cv", "outer"),
        "win": cfg.get("win"), "stride": cfg.get("stride"), "mode": cfg.get("mode"),
        "windows": m.get("windows"),
        "macro_f1": round(o.get("macro_f1", float("nan")), 4),
        "ci95": [round(ci[0], 4) if ci[0] is not None else None,
                 round(ci[1], 4) if ci[1] is not None else None],
        "accuracy": round(o.get("accuracy", float("nan")), 4),
        "fall": {k: round(pc.get("fall", {}).get(k, float("nan")), 4)
                 for k in ("precision", "recall", "f1")},
        "lying": {k: round(pc.get("intentional_lying", {}).get(k, float("nan")), 4)
                  for k in ("precision", "recall", "f1")},
        "normal": {k: round(pc.get("normal", {}).get(k, float("nan")), 4)
                   for k in ("precision", "recall", "f1")},
        "confusion": o.get("confusion"),
        "lying_false_fall": round(o.get("lying_false_fall_rate", float("nan")), 4),
        "params": m.get("params"),
        "ms_per_window": m.get("inference_ms_per_window"),
        "train_seconds": m.get("train_seconds"),
        "events": {"detected": ev.get("detected"), "fall_sequences": ev.get("fall_sequences"),
                   "false_events": ev.get("false_events"), "adl_sequences": ev.get("adl_sequences"),
                   "median_latency_s": ev.get("median_latency_s")},
        "subset": extra,
        "source": None,
    }


def collect(repo_root, extra_dir=None):
    recs = []

    for set_name, subset, _cv in REPO_SETS:
        for sub in ("mlp", "tcn", "stgcn"):
            p = os.path.join(repo_root, "acceptance", set_name, sub, "metrics.json")
            if not os.path.isfile(p):
                continue
            with io.open(p, encoding="utf-8") as f:
                m = json.load(f)
            r = _pick(m, subset)
            r["source"] = "acceptance/%s/%s/metrics.json" % (set_name, sub)
            r["weights_dir"] = "acceptance/%s/%s" % (set_name, sub)
            recs.append(r)

    if extra_dir and os.path.isdir(extra_dir):
        for d in sorted(glob.glob(os.path.join(extra_dir, "*"))):
            mp = os.path.join(d, "metrics.json")
            if not os.path.isfile(mp):
                continue
            name = os.path.basename(d)
            if "smoke" in name or "cvsmoke" in name:
                continue                       # 冒烟运行不进对比表
            with io.open(mp, encoding="utf-8") as f:
                m = json.load(f)
            cfg = m.get("config") or {}
            if cfg.get("seqs"):
                subset = "验收子集 10 段"
            else:
                subset = "URFD 全量 70 段"
            r = _pick(m, subset)
            r["source"] = os.path.basename(d) + "/metrics.json"
            recs.append(r)

    # 去重：仓库内的 acceptance/ 记录优先于外部 dl_out 记录（同一实验的两份拷贝）
    seen, uniq = {}, []
    for r in recs:
        key = (r["subset"], r["model"], r["cv"], r["win"], r["macro_f1"])
        if key in seen:
            if seen[key]["source"].startswith("acceptance/"):
                continue
            if r["source"].startswith("acceptance/"):
                uniq[uniq.index(seen[key])] = r
                seen[key] = r
            continue
        seen[key] = r
        uniq.append(r)
    recs = uniq

    recs.sort(key=lambda x: (x["subset"] != "验收子集 10 段", x["model"] or "",
                             x["cv"], x["win"] or 0))
    return recs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.PKG, "acceptance", "experiments_archive.json"))
    ap.add_argument("--extra", default=os.environ.get("FALL_DL_OUT") or C.OUT_DIR,
                    help="额外的训练输出目录（全量实验），不存在则忽略")
    args = ap.parse_args()

    recs = collect(C.PKG, args.extra)
    if not recs:
        print("没有任何 metrics.json，未生成档案")
        return 1

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "全部字段取自真实 metrics.json；nested 为可信口径，outer 含早停偏差",
        "protocols": {
            "nested": "外层按视频分组留出测试折；内层从训练折再切验证折选轮次；"
                      "用该轮数在完整训练折重训后，只在测试折评估一次",
            "outer": "旧口径：外层测试折直接参与早停选轮，指标偏乐观，仅用于追溯",
        },
        "records": recs,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("%-22s %-8s %-7s %-9s %-9s %s" % ("subset", "model", "cv", "F1", "win", "source"))
    for r in recs:
        print("%-22s %-8s %-7s %.4f    %-9s %s"
              % (r["subset"], r["model"], r["cv"], r["macro_f1"], r["win"], r["source"]))
    print("\n%d 条记录 -> %s" % (len(recs), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
