# -*- coding: utf-8 -*-
"""跨机位零样本验证：冻结模型在课内近景视频上的表现。

严格约束（写在代码里，便于核查）：
    - 不训练、不微调、不改权重：只 `torch.load` 已有 `fold*.pt`
    - 不调阈值：报警判据固定为 `argmax == fall`（与 docs/dl_results.md 的事件口径一致），
      另附 `p_fall >= 0.5` 的时刻供参考
    - 不改归一化：每条权重配对的 `fold*_norm.npz` 原样使用（mu/sd 来自该折训练数据）
    - 窗口与步长取各模型训练时的 `config.win` / `config.stride`；按秒换算成帧，
      因此 30fps（1.mp4）与 25fps（2.mp4）的时间跨度等价，不是「同样帧数」

用法::

    python -m dl.cross_camera                    # 默认输出到 dl_out/cross_camera/
    python -m dl.cross_camera --out <目录>
"""
import argparse
import io
import json
import os
import sys

import numpy as np
import torch

from . import config as C
from .data import features, pose_extract
from .predict import _prep, load_model

VIDEOS = [
    ("1", os.path.join("videos", "1.mp4")),
    ("2", os.path.join("videos", "2.mp4")),
]

# 需要评估的冻结模型（run 目录名，不含日期前缀则自动匹配最新一次）
MODELS = [
    ("mlp_1.0s", "mlp_win1.0_s0.25_rich_abl1s"),
    ("mlp_2.0s", "mlp_win2.0_s0.25_rich_full2s"),
    ("tcn_2.0s", "tcn_win2.0_s0.25_rich_full2s"),
]

FALL_ID = C.CLASS_TO_ID["fall"]


def resolve_run(suffix):
    """按 run 目录名的后缀匹配最新一次运行。"""
    cands = [d for d in os.listdir(C.OUT_DIR)
             if os.path.isdir(os.path.join(C.OUT_DIR, d)) and d.endswith(suffix)]
    if not cands:
        raise FileNotFoundError("找不到训练目录 *%s，请先跑 dl.train" % suffix)
    return os.path.join(C.OUT_DIR, sorted(cands)[-1])


def ensemble_predict(seq, run_dir, stride_sec=0.25):
    """5 折冻结权重逐窗推理，返回逐窗 dict 列表（含各折概率与一致性）。

    集成方式：对 5 折的 softmax 概率取算术平均（等价 5 模型投票的软版本），
    同时保留各折结果，用于量化「预测稳定性」。
    """
    with open(os.path.join(run_dir, "metrics.json"), encoding="utf-8") as f:
        cfg = json.load(f)["config"]
    win_sec = float(cfg["win"])
    mode = cfg.get("mode", "rich")
    node = cfg["model"] in ("stgcn",)

    per_fold = []
    for k in range(5):
        model, mu, sd, _ = load_model(run_dir, fold=k)
        W = max(2, int(round(win_sec * seq.fps)))
        S = max(1, int(round(stride_sec * seq.fps)))
        rows = []
        with torch.no_grad():
            for end in range(W - 1, seq.n_frames, S):
                x, m = _prep(seq, end - W + 1, end, mode, node, mu, sd)
                p = torch.softmax(model(x, m), dim=1).numpy()[0]
                rows.append({"end": end, "prob": p})
        per_fold.append(rows)

    n = len(per_fold[0])
    out = []
    for i in range(n):
        probs = np.stack([pd[i]["prob"] for pd in per_fold])       # (5, 3)
        mean = probs.mean(axis=0)
        preds = probs.argmax(axis=1)
        end = per_fold[0][i]["end"]
        out.append({
            "end": end,
            "t": round(end / seq.fps, 3),
            "p": mean,
            "pred": int(mean.argmax()),
            "fold_agree": float((preds == mean.argmax()).mean()),
            "p_fall_std": float(probs[:, FALL_ID].std()),
            "folds": probs,
        })
    return out, win_sec, cfg


def run_rule(video_path):
    """跑现行规则系统（能量门控版），返回事件与门控证据。"""
    import fall_detect as fd
    R = fd.detect(video_path)
    kept = []
    for e in R["events"]:
        kept.append({"t_start": e["t_start"], "t_confirmed": e.get("t_confirmed"),
                     "routes": e.get("routes"), "gate_pass": e.get("gate_pass", True),
                     "energy": e.get("energy")})
    return {
        "fps": R["fps"], "size": R["size"],
        "events": kept,
        "rejected": R["rejected"],
        "raw_A": R["ev_a"], "raw_B": R["ev_b"],
    }, R


def _rule_state(rule, t_end):
    """规则系统是状态机：一旦确认即持续报警。返回 (state, t_start, t_confirmed)。"""
    for e in rule["events"]:
        tc = e["t_confirmed"] if e["t_confirmed"] is not None else e["t_start"]
        if t_end >= tc:
            return 1, e["t_start"], tc
    return 0, "", ""


def write_long_csv(path, video, seq, systems, rule, onset):
    """长表：一行 = 一个系统的窗口。三个系统窗口长度不同，不能按索引对齐。"""
    cols = ["video", "fps", "system", "win_sec", "t_win_start", "t_win_end",
            "frame_start", "frame_end",
            "p_normal", "p_fall", "p_lying", "pred", "alarm",
            "fold_agree", "p_fall_std",
            "rule_alarm_at_t", "rule_event_start", "rule_event_confirmed",
            "gt_onset_s", "gt_source"]
    names = {v: k for k, v in C.CLASS_TO_ID.items()}
    rows = []
    for tag, s in systems.items():
        W = max(2, int(round(s["win"] * seq.fps)))
        for r in s["rows"]:
            ra, rs, rc = _rule_state(rule, r["t"])
            rows.append({
                "video": video, "fps": seq.fps, "system": tag, "win_sec": s["win"],
                "t_win_start": round((r["end"] - W + 1) / seq.fps, 3),
                "t_win_end": r["t"],
                "frame_start": r["end"] - W + 1, "frame_end": r["end"],
                "p_normal": round(float(r["p"][0]), 4),
                "p_fall": round(float(r["p"][FALL_ID]), 4),
                "p_lying": round(float(r["p"][2]), 4),
                "pred": names[int(r["p"].argmax())],
                "alarm": int(int(r["p"].argmax()) == FALL_ID),
                "fold_agree": round(r["fold_agree"], 2),
                "p_fall_std": round(r["p_fall_std"], 4),
                "rule_alarm_at_t": ra, "rule_event_start": rs,
                "rule_event_confirmed": rc,
                "gt_onset_s": onset["onset"] if onset else "",
                "gt_source": onset["source"] if onset else "无标注",
            })
    _dump_csv(path, cols, rows)
    return rows


def write_wide_csv(path, video, seq, systems, rule, onset, pair=("mlp_2.0s", "tcn_2.0s")):
    """宽表：同一窗口长度下 MLP 与 TCN 并列（默认 2.0s），便于逐窗对照。"""
    a, b = pair
    if a not in systems or b not in systems:
        return None
    ra, rb = systems[a]["rows"], systems[b]["rows"]
    n = min(len(ra), len(rb))
    W = max(2, int(round(systems[a]["win"] * seq.fps)))
    names = {v: k for k, v in C.CLASS_TO_ID.items()}
    cols = ["video", "fps", "t_win_start", "t_win_end", "frame_start", "frame_end",
            "%s_p_normal" % a, "%s_p_fall" % a, "%s_p_lying" % a, "%s_pred" % a,
            "%s_fold_agree" % a,
            "%s_p_normal" % b, "%s_p_fall" % b, "%s_p_lying" % b, "%s_pred" % b,
            "%s_fold_agree" % b,
            "pred_agree", "rule_alarm_at_t", "rule_event_start",
            "gt_onset_s", "gt_source"]
    rows = []
    for i in range(n):
        x, y = ra[i], rb[i]
        if x["end"] != y["end"]:
            continue
        rr, rs, _ = _rule_state(rule, x["t"])
        rows.append({
            "video": video, "fps": seq.fps,
            "t_win_start": round((x["end"] - W + 1) / seq.fps, 3), "t_win_end": x["t"],
            "frame_start": x["end"] - W + 1, "frame_end": x["end"],
            "%s_p_normal" % a: round(float(x["p"][0]), 4),
            "%s_p_fall" % a: round(float(x["p"][FALL_ID]), 4),
            "%s_p_lying" % a: round(float(x["p"][2]), 4),
            "%s_pred" % a: names[int(x["p"].argmax())],
            "%s_fold_agree" % a: round(x["fold_agree"], 2),
            "%s_p_normal" % b: round(float(y["p"][0]), 4),
            "%s_p_fall" % b: round(float(y["p"][FALL_ID]), 4),
            "%s_p_lying" % b: round(float(y["p"][2]), 4),
            "%s_pred" % b: names[int(y["p"].argmax())],
            "%s_fold_agree" % b: round(y["fold_agree"], 2),
            "pred_agree": int(int(x["p"].argmax()) == int(y["p"].argmax())),
            "rule_alarm_at_t": rr, "rule_event_start": rs,
            "gt_onset_s": onset["onset"] if onset else "",
            "gt_source": onset["source"] if onset else "无标注",
        })
    _dump_csv(path, cols, rows)
    return rows


def _dump_csv(path, cols, rows):
    import csv
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def first_alarm(rows):
    """首个 argmax==fall 的窗口；返回 (t, p_fall, fold_agree) 或 None。"""
    for r in rows:
        if int(r["p"].argmax()) == FALL_ID:
            return {"t": r["t"], "p_fall": round(float(r["p"][FALL_ID]), 4),
                    "fold_agree": r["fold_agree"], "p_fall_std": round(r["p_fall_std"], 4)}
    return None


def stability(rows):
    """报警前后预测稳定性：类别翻转次数 + 首末 3 窗的折间一致性。"""
    seqp = [int(r["p"].argmax()) for r in rows]
    flips = sum(1 for a, b in zip(seqp, seqp[1:]) if a != b)
    agree = [r["fold_agree"] for r in rows]
    return {
        "n_windows": len(rows),
        "class_flips": flips,
        "fold_agree_mean": round(float(np.mean(agree)), 3) if agree else None,
        "fold_agree_min": round(float(np.min(agree)), 3) if agree else None,
        "p_fall_std_mean": round(float(np.mean([r["p_fall_std"] for r in rows])), 4) if rows else None,
        "p_fall_peak": round(float(max(r["p"][FALL_ID] for r in rows)), 4) if rows else None,
        "p_fall_median": round(float(np.median([r["p"][FALL_ID] for r in rows])), 4) if rows else None,
    }


def draw_timeline(path, video, seq, systems, rule, onset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=160)
    colors = {"mlp_1.0s": "#1f77b4", "mlp_2.0s": "#2ca02c", "tcn_2.0s": "#d62728"}
    for tag, s in systems.items():
        ts = [r["t"] for r in s["rows"]]
        ps = [float(r["p"][FALL_ID]) for r in s["rows"]]
        lo = [float(r["folds"][:, FALL_ID].min()) for r in s["rows"]]
        hi = [float(r["folds"][:, FALL_ID].max()) for r in s["rows"]]
        c = colors.get(tag, "gray")
        ax.plot(ts, ps, "-o", ms=3, lw=1.6, color=c, label="%s  p(fall)" % tag)
        ax.fill_between(ts, lo, hi, color=c, alpha=0.12, lw=0)

    for e in rule["events"]:
        ax.axvspan(e["t_start"], min(seq.duration, (e["t_confirmed"] or e["t_start"])),
                   color="orange", alpha=0.25, lw=0,
                   label="rule event" if e is rule["events"][0] else None)

    if onset and onset.get("onset") is not None:
        ax.axvline(onset["onset"], color="black", ls="--", lw=1,
                   label="est. onset (%.2fs)" % onset["onset"])

    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("p(fall)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, seq.duration)
    ax.set_title("%s  |  %d fps, %d frames, %.2fs" % (video, seq.fps, seq.n_frames, seq.duration))
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(C.OUT_DIR, "cross_camera"))
    ap.add_argument("--stride", type=float, default=0.25)
    ap.add_argument("--video-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 人工目视估计的跌倒起始时刻（非官方标注，来源与方法见 docs/cross_camera.md）
    onsets = load_onsets(os.path.join(args.out, "onsets.json"))

    summary = []
    for vid, rel in VIDEOS:
        vpath = os.path.join(args.video_dir, rel)
        if not os.path.exists(vpath):
            print("[跳过] %s 不存在" % vpath)
            continue
        seq = pose_extract.extract(vpath, name="video" + vid,
                                   cache_json=os.path.join(args.out, "kp_%s.json" % vid))
        print("\n=== %s.mp4 | %d 帧 | %.2f fps | %dx%d | 姿态帧 %d/%d ===" % (
            vid, seq.n_frames, seq.fps, seq.width, seq.height,
            int(seq.frame_ok.sum()), seq.n_frames))

        rule, R = run_rule(vpath)
        print("规则系统: %d 个事件 | 门控否决 %d" % (len(rule["events"]), len(rule["rejected"])))
        for e in rule["events"]:
            print("   t_start %.2fs  t_confirmed %s  route %s  gate %s" % (
                e["t_start"], e["t_confirmed"], e["routes"], e["gate_pass"]))

        systems = {}
        for tag, suffix in MODELS:
            run_dir = resolve_run(suffix)
            rows, win_sec, cfg = ensemble_predict(seq, run_dir, args.stride)
            systems[tag] = {"rows": rows, "win": win_sec, "cfg": cfg, "run": run_dir}
            fa = first_alarm(rows)
            st = stability(rows)
            print("%-9s win %.1fs | 窗口 %d | 首报 %s | 类别翻转 %d | 折间一致 %.2f | 峰值 p=%.3f" % (
                tag, win_sec, st["n_windows"],
                ("%.2fs (p=%.3f)" % (fa["t"], fa["p_fall"])) if fa else "未报警",
                st["class_flips"], st["fold_agree_mean"], st["p_fall_peak"]))
            summary.append({
                "video": vid, "fps": seq.fps, "frames": seq.n_frames, "duration": round(seq.duration, 3),
                "system": tag, "win_sec": win_sec,
                "n_windows": st["n_windows"],
                "detected": bool(fa), "alarm_time": fa["t"] if fa else None,
                "p_fall_at_alarm": fa["p_fall"] if fa else None,
                "fold_agree_at_alarm": fa["fold_agree"] if fa else None,
                "p_fall_peak": st["p_fall_peak"], "p_fall_median": st["p_fall_median"],
                "class_flips": st["class_flips"],
                "fold_agree_mean": st["fold_agree_mean"],
                "p_fall_std_mean": st["p_fall_std_mean"],
                "run": os.path.basename(run_dir),
            })

        onset = onsets.get(vid)
        long_path = os.path.join(args.out, "windows_all_video%s.csv" % vid)
        write_long_csv(long_path, vid, seq, systems, rule, onset)
        wide_path = os.path.join(args.out, "windows_mlp_vs_tcn_video%s.csv" % vid)
        write_wide_csv(wide_path, vid, seq, systems, rule, onset)
        png_path = os.path.join(args.out, "timeline_video%s.png" % vid)
        draw_timeline(png_path, vid, seq, systems, rule, onset)
        print("已写出 %s / %s / %s" % (os.path.basename(long_path),
                                       os.path.basename(wide_path),
                                       os.path.basename(png_path)))

        # 规则系统的汇总行
        first_conf = min((e["t_confirmed"] or e["t_start"]) for e in rule["events"]) if rule["events"] else None
        summary.append({
            "video": vid, "fps": seq.fps, "frames": seq.n_frames, "duration": round(seq.duration, 3),
            "system": "rule(energy gate)", "win_sec": None, "n_windows": None,
            "detected": bool(rule["events"]),
            "alarm_time": first_conf,
            "p_fall_at_alarm": None, "fold_agree_at_alarm": None,
            "p_fall_peak": None, "p_fall_median": None,
            "class_flips": None, "fold_agree_mean": None, "p_fall_std_mean": None,
            "run": "-",
        })

        # 写入该视频的原始事件
        with io.open(os.path.join(args.out, "rule_events_video%s.json" % vid), "w",
                     encoding="utf-8") as f:
            json.dump(rule, f, ensure_ascii=False, indent=2)

    write_summary(os.path.join(args.out, "summary.csv"), summary, onsets)
    print("\n汇总: %s" % os.path.join(args.out, "summary.csv"))
    return 0


def load_onsets(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def write_summary(path, rows, onsets):
    import csv
    cols = ["video", "fps", "frames", "duration", "system", "win_sec", "n_windows",
            "detected", "alarm_time", "p_fall_at_alarm", "fold_agree_at_alarm",
            "p_fall_peak", "p_fall_median", "class_flips", "fold_agree_mean",
            "p_fall_std_mean", "gt_onset_s", "delay_s", "run"]
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            o = onsets.get(r["video"]) or {}
            on = o.get("onset")
            r = dict(r)
            r["gt_onset_s"] = on if on is not None else ""
            r["delay_s"] = round(r["alarm_time"] - on, 3) if (r["alarm_time"] is not None and on is not None) else ""
            w.writerow({k: r.get(k, "") for k in cols})


if __name__ == "__main__":
    sys.exit(main())
