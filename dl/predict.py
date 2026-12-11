# -*- coding: utf-8 -*-
"""在线推理：滑动窗口 + 逐帧更新，只用历史帧，输出事件与置信度。

用法::

    # 从关键点缓存（已抽好的 33 点）推理，最快，用于验证模型行为
    python -m dl.predict --run <run_dir> --seq fall-01-cam0

    # 从视频端到端（内部调 MediaPipe Pose）
    python -m dl.predict --run <run_dir> --video ../fall_datasets/urfd/rgb/fall-01-cam0.mp4
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

from . import config as C
from .data import features, pose_source
from .models import MLP, STGCN, TCN

NODE_MODELS = {"stgcn"}


def load_model(run_dir, fold=0):
    ck = torch.load(os.path.join(run_dir, "fold%d.pt" % fold), map_location="cpu")
    with open(os.path.join(run_dir, "metrics.json"), encoding="utf-8") as f:
        cfg = json.load(f)["config"]
    name = cfg["model"]
    in_dim = int(ck["in_dim"])
    if name == "tcn":
        m = TCN(in_dim, 3, ch=cfg["ch"], drop=cfg["drop"])
    elif name == "mlp":
        m = MLP(in_dim, 3, hidden=cfg["ch"] * 2, drop=0.3)
    elif name == "stgcn":
        m = STGCN(in_ch=in_dim, n_classes=3, widths=(cfg["ch"],) * 3, drop=cfg["drop"])
    else:
        raise ValueError(name)
    m.load_state_dict(ck["state"])
    m.eval()

    z = np.load(os.path.join(run_dir, "fold%d_norm.npz" % fold))
    return m, z["mu"], z["sd"], cfg


def _prep(seq, start, end, mode, node, mu, sd):
    if node:
        arr, mask = features.node_tensor(seq, mode)
        x = arr[start:end + 1].transpose(1, 0, 2)          # (C,T,V)
        m = mask[start:end + 1]
        x = (x - mu.reshape(-1, 1, 1)) / sd.reshape(-1, 1, 1)
        x = np.nan_to_num(x, nan=0.0)
        return torch.from_numpy(x[None].astype(np.float32)), torch.from_numpy(m[None].astype(np.float32))
    arr = features.flat_tensor(seq, mode)
    x = arr[start:end + 1]
    x = (x - mu) / sd
    x = np.nan_to_num(x, nan=0.0)
    return torch.from_numpy(x[None].astype(np.float32)), None


def predict_sequence(seq, model, mu, sd, cfg, win_sec=2.0, stride_sec=0.25):
    """逐窗推理：每个窗只用 [end-W+1, end]，等价于在线滑窗。"""
    mode = cfg.get("mode", "rich")
    node = cfg["model"] in NODE_MODELS
    W = max(2, int(round(win_sec * seq.fps)))
    S = max(1, int(round(stride_sec * seq.fps)))
    out = []
    with torch.no_grad():
        for end in range(W - 1, seq.n_frames, S):
            x, m = _prep(seq, end - W + 1, end, mode, node, mu, sd)
            p = torch.softmax(model(x, m), dim=1).numpy()[0]
            out.append({"end": end, "t": round(end / seq.fps, 3),
                        "cls": int(np.argmax(p)), "prob": p.tolist()})
    return out


def events_from(preds, thr=0.5, gap_frames=15):
    """连续的跌倒窗合并成事件。"""
    ev, cur = [], []
    for p in preds:
        if p["cls"] == C.CLASS_TO_ID["fall"] and p["prob"][C.CLASS_TO_ID["fall"]] >= thr:
            if cur and p["end"] - cur[-1]["end"] > gap_frames:
                ev.append(cur)
                cur = []
            cur.append(p)
        else:
            if cur:
                ev.append(cur)
                cur = []
    if cur:
        ev.append(cur)
    return [{"t_start": e[0]["t"], "t_end": e[-1]["t"],
             "peak_prob": round(max(x["prob"][C.CLASS_TO_ID["fall"]] for x in e), 4)}
            for e in ev]


def read_video_kp(path):
    """从视频抽 33 关键点，返回与 cache/kp 同构的最小序列对象。"""
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kps, vis, ok = [], [], []
    while True:
        good, frame = cap.read()
        if not good:
            break
        h, w = frame.shape[:2]
        r = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if r.pose_landmarks:
            pts = [(p.x, p.y) for p in r.pose_landmarks.landmark]
            vv = [float(p.visibility) for p in r.pose_landmarks.landmark]
            kps.append(pts)
            vis.append(vv)
            ok.append(True)
        else:
            kps.append([(np.nan, np.nan)] * 33)
            vis.append([0.0] * 33)
            ok.append(False)
    cap.release()
    pose.close()

    n = len(kps)
    kp = np.array(kps, dtype=np.float32)
    seq = pose_source.Sequence(
        name=os.path.basename(path), fps=float(fps), width=0, height=0,
        kp=kp, vis=np.array(vis, dtype=np.float32), frame_ok=np.array(ok),
        labels=np.full(n, C.LABEL_UNANNOTATED, dtype=np.int8),
        seq_class="adl", fold=-1)
    return seq


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="训练输出目录（含 fold0.pt / metrics.json）")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seq", default=None, help="关键点缓存里的序列名，如 fall-01-cam0")
    ap.add_argument("--video", default=None)
    ap.add_argument("--win", type=float, default=None)
    ap.add_argument("--stride", type=float, default=None)
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    model, mu, sd, cfg = load_model(args.run, args.fold)
    win = args.win if args.win else cfg["win"]
    stride = args.stride if args.stride else cfg["stride"]

    if args.seq:
        seq = pose_source.load_sequence(args.seq)
        truth = "官方标签 0 起点: %s" % (
            round(int(np.where(seq.labels == C.LABEL_TRANSITION)[0][0]) / seq.fps, 3)
            if (seq.labels == C.LABEL_TRANSITION).any() else "无（非跌倒序列）")
    elif args.video:
        seq = read_video_kp(args.video)
        truth = "视频推理，无真值"
    else:
        print("需要 --seq 或 --video")
        return 1

    preds = predict_sequence(seq, model, mu, sd, cfg, win, stride)
    ev = events_from(preds, args.thr)
    print("序列 %s | %d 帧 | %.2fs | %s" % (seq.name, seq.n_frames, seq.duration, truth))
    print("模型 %s | 窗口 %.1fs | 步长 %.2fs | 窗口数 %d"
          % (cfg["model"], win, stride, len(preds)))
    print("检出事件 %d 个:" % len(ev))
    for e in ev:
        print("  %6.2fs ~ %6.2fs  峰值概率 %.3f" % (e["t_start"], e["t_end"], e["peak_prob"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
