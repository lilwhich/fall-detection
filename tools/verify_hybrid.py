# -*- coding: utf-8 -*-
"""混合融合（规则 + B 路姿态否决 + DL 语义复核）在 URFD 70 段上的可复现验证。

流程
----
1. 对 URFD `rgb/*.mp4`（320×240 裁切版）逐段调用 `fall_detect.detect()`（含 `b_pose_veto`）；
2. 用 `acceptance/models_full_nested/{mlp,tcn}/oof.csv` 的冻结 nested OOF 概率
   （988 窗，1.0 s 窗 / 0.25 s 步长）构造 `dl.fusion.fuse_rule_and_dl` 需要的 dl_dict；
3. 按 `dl/fusion.py` 默认参数（w_mlp=0.6、p_thr=0.50、margin=1.0 s、min_pose_rate=0.65）融合；
4. 事件级指标按 `dl/evaluate.py` 口径：跌倒分母固定 30；
   fall_extra = 跌倒序列上落在 [onset-1s, onset+2s] 之外的事件（onset = 官方标注首个 0 帧）。

用法::

    <venv>/python.exe tools/verify_hybrid.py               # 约 2 分钟（6 进程）
    <venv>/python.exe tools/verify_hybrid.py --out out.json --workers 6
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dl import config as C, fusion          # noqa: E402
from dl.data import pose_source             # noqa: E402

RGB_DIR = os.path.join(C.URFD, "rgb")
MODELS_DIR = os.path.join(ROOT, "acceptance", "models_full_nested")
WIN_SEC = 1.0
STRIDE_SEC = 0.25


def _detect_one(args):
    name, path, root = args
    if root not in sys.path:
        sys.path.insert(0, root)
    import fall_detect as fd
    R = fd.detect(path)
    ok = [1 if f.get("ok") else 0 for f in R["feats"]]
    return {
        "name": name,
        "fps": float(R["fps"]),
        "n_frames": len(ok),
        "ok": ok,
        "pose_rate": round(sum(ok) / float(max(1, len(ok))), 4),
        "events": [{"t": round(float(e["t_start"]), 3), "routes": e.get("routes")}
                   for e in R["events"]],
        "rejected": [round(float(e["t_start"]), 3) for e in R["rejected"]],
        "b_vetoed": [round(float(e["t_start"]), 3) for e in R["b_vetoed"]],
    }


def _load_oof(model):
    out = {}
    path = os.path.join(MODELS_DIR, model, "oof.csv")
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["seq"], []).append(
                (int(r["end_frame"]), float(r["p_normal"]), float(r["p_fall"]), float(r["p_lying"])))
    return out


def _build_dl_dict(fps, ok, rows_mlp, rows_tcn, pose_rate):
    W = max(2, int(round(WIN_SEC * fps)))

    def one(rows):
        times, probs, cov = [], [], []
        for end, pn, pf, pl in sorted(rows):
            s = max(0, end - W + 1)
            seg = ok[s:end + 1]
            times.append(round(end / fps, 3))
            probs.append([pn, pf, pl])
            cov.append(sum(seg) / float(max(1, len(seg))))
        return {"times": times, "probs": probs, "pose_cov": cov, "pose_rate": pose_rate}

    return {"mlp": one(rows_mlp), "tcn": one(rows_tcn)}


def event_metrics(seqs, events_by_seq):
    """与 dl/evaluate.py 同口径的事件级指标。events_by_seq: {name: [t_sec, ...]}。"""
    detected, fall_extra, adl_false = 0, 0, 0
    adl_false_seqs, missed, extras, lat = [], [], [], []
    for name in sorted(seqs):
        s = seqs[name]
        evs = events_by_seq.get(name, [])
        if s.seq_class == "adl":
            if evs:
                adl_false += len(evs)
                adl_false_seqs.append((name, len(evs)))
            continue
        onset = [i for i in range(s.n_frames) if s.labels[i] == C.LABEL_TRANSITION]
        if not onset:
            fall_extra += len(evs)
            extras.append((name, None, evs))
            continue
        t_on = onset[0] / float(s.fps)
        hit, ex = None, 0
        for t in evs:
            if t_on - 1.0 <= t <= t_on + 2.0:
                if hit is None:
                    hit = t
            else:
                ex += 1
        if hit is not None:
            detected += 1
            lat.append(hit - t_on)
        else:
            missed.append(name)
        if ex:
            fall_extra += ex
            extras.append((name, round(t_on, 2), evs))
    tp = detected
    fp = adl_false + fall_extra
    fn = 30 - detected
    p = tp / float(tp + fp) if (tp + fp) else 0.0
    r = tp / 30.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    lat.sort()
    median_lat = lat[len(lat) // 2] if lat else None
    return {
        "detected": detected, "fall_sequences": 30,
        "missed": missed, "adl_false_events": adl_false, "adl_false_seqs": adl_false_seqs,
        "fall_extra_events": fall_extra, "fall_extra_detail": extras,
        "total_false_events": fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        "median_latency_s": round(median_lat, 3) if median_lat is not None else None,
    }


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not os.path.isdir(RGB_DIR):
        print("找不到 URFD rgb 目录：%s（设置 FALL_URFD 后重试）" % RGB_DIR)
        return 2
    for m in ("mlp", "tcn"):
        if not os.path.isfile(os.path.join(MODELS_DIR, m, "oof.csv")):
            print("找不到冻结 OOF：%s/%s/oof.csv" % (MODELS_DIR, m))
            return 2

    seqs = {s.name: s for s in pose_source.load_all()}
    names = sorted(seqs)
    print("URFD 序列 %d 段 | rgb: %s" % (len(names), RGB_DIR))
    t0 = time.time()
    rule = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        jobs = [(n, os.path.join(RGB_DIR, n + ".mp4"), ROOT) for n in names]
        for i, r in enumerate(ex.map(_detect_one, jobs), 1):
            rule.append(r)
            print("[%2d/%2d] %-14s pose=%.3f events=%d vetoed=%d"
                  % (i, len(names), r["name"], r["pose_rate"], len(r["events"]),
                     len(r["b_vetoed"])), flush=True)
    print("规则检测完成，用时 %.1fs" % (time.time() - t0))

    oof_mlp, oof_tcn = _load_oof("mlp"), _load_oof("tcn")
    rule_events, fusion_events = {}, {}
    reasons = {}
    vetoed_total, fusion_vetoed = 0, 0
    for r in rule:
        name = r["name"]
        evs = [{"t_start": e["t"], "routes": e["routes"]} for e in r["events"]]
        rule_events[name] = [e["t"] for e in r["events"]]
        vetoed_total += len(r["b_vetoed"])
        dl = _build_dl_dict(r["fps"], r["ok"], oof_mlp.get(name, []), oof_tcn.get(name, []),
                            r["pose_rate"])
        out = fusion.fuse_rule_and_dl(
            evs, dl, w_mlp=fusion.W_MLP_DEFAULT, p_thr=fusion.P_THR_DEFAULT,
            margin_sec=fusion.MARGIN_DEFAULT, min_pose_rate=fusion.MIN_POSE_RATE_DEFAULT)
        fusion_events[name] = [e["t"] for e in out["events"]]
        fusion_vetoed += len(out["rejected"])
        for e in out["events"]:
            reasons[e.get("fusion_reason")] = reasons.get(e.get("fusion_reason"), 0) + 1
        for e in out["rejected"]:
            reasons["vetoed:" + str(e.get("fusion_reason"))] = \
                reasons.get("vetoed:" + str(e.get("fusion_reason")), 0) + 1

    m_rule = event_metrics(seqs, rule_events)
    m_fusion = event_metrics(seqs, fusion_events)

    print("\n== 规则系统（HEAD，含 b_pose_veto，URFD 70 段 / 官方 onset 口径）==")
    print(json.dumps(m_rule, ensure_ascii=False))
    print("\n== 混合融合（w_mlp=%.1f, p_thr=%.2f, margin=%.1fs, min_pose_rate=%.2f）==" % (
        fusion.W_MLP_DEFAULT, fusion.P_THR_DEFAULT, fusion.MARGIN_DEFAULT,
        fusion.MIN_POSE_RATE_DEFAULT))
    print(json.dumps(m_fusion, ensure_ascii=False))
    print("\nB 路候选被姿态否决: %d 个 | 融合否决规则事件: %d 个 | 融合判定分布: %s"
          % (vetoed_total, fusion_vetoed, json.dumps(reasons, ensure_ascii=False)))

    print("\n| 系统 | 检出 | ADL 误报 | fall_extra | 总误报 | Precision | Recall | F1 |")
    print("|---|---|---|---|---|---|---|---|")
    for label, m in (("规则（HEAD，含 b_pose_veto）", m_rule), ("混合融合（规则 + DL 复核）", m_fusion)):
        print("| %s | %d/30 | %d | %d | %d | %.4f | %.4f | %.4f |" % (
            label, m["detected"], m["adl_false_events"], m["fall_extra_events"],
            m["total_false_events"], m["precision"], m["recall"], m["f1"]))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"rule": m_rule, "fusion": m_fusion, "b_vetoed_total": vetoed_total,
                       "fusion_reasons": reasons,
                       "params": {"w_mlp": fusion.W_MLP_DEFAULT, "p_thr": fusion.P_THR_DEFAULT,
                                  "margin_sec": fusion.MARGIN_DEFAULT,
                                  "min_pose_rate": fusion.MIN_POSE_RATE_DEFAULT}},
                      f, ensure_ascii=False, indent=1)
        print("\n已写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
