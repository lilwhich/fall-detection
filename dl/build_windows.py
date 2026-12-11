# -*- coding: utf-8 -*-
"""P1 验收：统计窗口数量、类别分布、掩码比例。

运行::

    <venv>/python.exe -m dl.build_windows
    <venv>/python.exe -m dl.build_windows --win 1.0 2.0 3.0
"""
import argparse
import sys

import numpy as np

from . import config as C
from .data import features, pose_source, window

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", nargs="+", type=float, default=[2.0])
    ap.add_argument("--stride", type=float, default=0.5)
    ap.add_argument("--min-pose", type=float, default=0.5)
    args = ap.parse_args()

    seqs = pose_source.load_all()
    print("序列数: %d | 总帧数: %d" % (len(seqs), sum(s.n_frames for s in seqs)))

    tot_pose = sum(int(s.frame_ok.sum()) for s in seqs)
    tot = sum(s.n_frames for s in seqs)
    print("有姿态帧: %d (%.1f%%) | 无姿态帧: %d (%.1f%%)"
          % (tot_pose, 100 * tot_pose / tot, tot - tot_pose, 100 * (tot - tot_pose) / tot))

    for win_sec in args.win:
        windows, dropped = window.build_index(seqs, win_sec, args.stride, args.min_pose)
        st = window.stats(windows)
        names = list(C.CLASS_NAMES)
        print("\n=== 窗口 %.1fs / 步长 %.1fs ===" % (win_sec, args.stride))
        print("窗口总数: %d | 丢弃: %s" % (len(windows), dropped))
        head = "  %-18s" % "类别" + "".join("  折%d" % f for f in sorted(
            {w.fold for w in windows})) + "    合计"
        print(head)
        for lab in sorted(st):
            row = st[lab]
            total = sum(row.values())
            line = "  %-18s" % names[lab] + "".join("%5d" % row.get(f, 0) for f in sorted(row)) \
                   + "%8d" % total
            print(line)
        print("  类别权重:", np.round(window.class_weights(windows), 3))

        # 掩码比例抽样：每类取 20 个窗口
        ds = window.WindowDataset(seqs, windows, mode="rich")
        rng = np.random.default_rng(0)
        for lab in sorted(st):
            idx = [i for i, w in enumerate(windows) if w.label == lab]
            pick = rng.choice(idx, size=min(20, len(idx)), replace=False)
            ratios = []
            for i in pick:
                _, m, _, _ = ds[i]
                ratios.append(float(m.sum()) / m.size)
            print("  %-18s 有效关键点占比 均值 %.3f 最低 %.3f"
                  % (names[lab], float(np.mean(ratios)), float(np.min(ratios))))


if __name__ == "__main__":
    main()
