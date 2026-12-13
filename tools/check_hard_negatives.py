# -*- coding: utf-8 -*-
"""困难负样本清单校验（对应 docs/hard_negative_protocol.md）。

只做**规范性**检查：字段、枚举、时间自洽、ID 唯一、同视频不跨 split、test 不含 C 级、
类别最低段数。不检查视频文件本身（采集阶段没有文件也能先校验清单）。

用法::

    python tools/check_hard_negatives.py docs/hard_negatives.csv
退出码: 0 通过 / 1 有问题 / 2 文件不可读
"""
from __future__ import annotations

import csv
import io
import sys
from collections import Counter

CATEGORIES = {"bend", "squat", "sit", "kneel", "lie_slow", "walk", "occlude", "fall_like"}
MIN_COUNT = {"bend": 8, "squat": 8, "sit": 8, "kneel": 5,
             "lie_slow": 5, "walk": 8, "occlude": 8, "fall_like": 5}
REQUIRED = ["video_id", "source", "duration_s", "fps", "width", "height", "category",
            "pose_rate", "t_begin_s", "t_end_s", "reliability", "camera", "split", "note"]
SPLITS = {"train", "val", "test"}
RELIABILITY = {"A", "B", "C"}


def main(path):
    try:
        rows = list(csv.DictReader(io.open(path, encoding="utf-8-sig")))
    except Exception as exc:
        print("读不了 %s：%s" % (path, exc))
        return 2
    if rows and rows[0].get("video_id") == "EXAMPLE":
        rows = rows[1:]

    errs, warns = [], []
    if not rows:
        errs.append("清单为空（只有表头或示例行）")
    for i, r in enumerate(rows, 2):
        miss = [k for k in REQUIRED if k not in r]
        if miss:
            errs.append("第 %d 行缺字段：%s" % (i, ", ".join(miss)))
            continue
        if not r["video_id"]:
            errs.append("第 %d 行 video_id 为空" % i)
        if r["category"] not in CATEGORIES:
            errs.append("第 %d 行 category=%r 不在约定枚举内" % (i, r["category"]))
        if r["split"] not in SPLITS:
            errs.append("第 %d 行 split=%r 非法" % (i, r["split"]))
        if r["reliability"] not in RELIABILITY:
            errs.append("第 %d 行 reliability=%r 非法" % (i, r["reliability"]))
        try:
            dur, fps = float(r["duration_s"]), float(r["fps"])
            t0, t1 = float(r["t_begin_s"]), float(r["t_end_s"])
            cov = float(r["pose_rate"])
        except ValueError:
            errs.append("第 %d 行数值字段无法解析" % i)
            continue
        if not (0 <= t0 < t1 <= dur + 0.11):
            errs.append("第 %d 行时间区间非法：%.2f~%.2f，时长 %.1f" % (i, t0, t1, dur))
        if not (0.0 <= cov <= 1.0):
            errs.append("第 %d 行 pose_rate=%.2f 越界" % (i, cov))
        if fps < 25:
            warns.append("第 %d 行 fps=%.1f < 25（规范要求 ≥25）" % (i, fps))
        if int(r["width"]) < 640:
            warns.append("第 %d 行宽度 %s < 640" % (i, r["width"]))
        if r["split"] == "test" and r["reliability"] == "C":
            errs.append("第 %d 行：test 集不允许 C 级标注（%s）" % (i, r["video_id"]))

    ids = [r["video_id"] for r in rows]
    for vid, c in Counter(ids).items():
        if c > 1:
            errs.append("video_id 重复：%s ×%d" % (vid, c))
    per_video_split = {}
    for r in rows:
        per_video_split.setdefault(r["video_id"], set()).add(r["split"])
    for vid, ss in per_video_split.items():
        if len(ss) > 1:
            errs.append("同一视频跨 split：%s -> %s" % (vid, sorted(ss)))

    by_cat = Counter(r["category"] for r in rows if r["category"] in CATEGORIES)
    by_split = Counter(r["split"] for r in rows)
    print("记录 %d 条；split 分布 %s" % (len(rows), dict(by_split)))
    for cat in sorted(CATEGORIES):
        n = by_cat.get(cat, 0)
        need = MIN_COUNT[cat]
        flag = "OK  " if n >= need else "不足"
        print("  %s %-10s %2d / %d" % (flag, cat, n, need))
        if n < need:
            warns.append("类别 %s 只有 %d 段（规范 ≥%d）" % (cat, n, need))

    for w in warns:
        print("WARN  " + w)
    for e in errs:
        print("FAIL  " + e)
    print("\n%s（FAIL %d / WARN %d）" % ("通过" if not errs else "未通过", len(errs), len(warns)))
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "docs/hard_negatives.csv"))
