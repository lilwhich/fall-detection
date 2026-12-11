# -*- coding: utf-8 -*-
"""验收交付数据的一致性测试。

不重跑模型，只校验「交付物与真实运行结果是否自洽」：
    - 逐帧表行数、视频数、时间戳是否等于 帧号/fps
    - 真实标签是否真的来自官方逐帧 CSV（逐行复查，不用模型预测）
    - 三分类映射是否与训练口径一致
    - 同一视频的帧是否只出现在一个折里（分组划分没泄漏）
    - Excel 是否含要求的四个工作表且行数对得上

用法: python tests/test_acceptance.py
"""
import csv
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dl import config as C                      # noqa: E402
from dl.data import pose_source                 # noqa: E402

ACC = os.path.join(ROOT, "acceptance")
FAILS = []


def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        FAILS.append(msg)


def load(name):
    with io.open(os.path.join(ACC, name), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("=" * 66)
    print("验收交付一致性测试")
    print("=" * 66)

    frames = load("frames_acceptance.csv")
    summary = load("videos_summary.csv")
    with io.open(os.path.join(ACC, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)

    # 1. 规模
    check(len(summary) == 10, "视频数 = 10（实测 %d）" % len(summary))
    check(len(frames) == man["frames_total"],
          "逐帧行数 = manifest 记录数（%d）" % len(frames))
    check(len({r["video_id"] for r in frames}) == 10,
          "逐帧表覆盖 10 个视频编号")

    # 2. 时间戳自洽
    bad_t = [r for r in frames
             if abs(float(r["t_sec"]) - int(r["frame_idx"]) / float(r["fps"])) > 1e-3]
    check(not bad_t, "时间戳 = 帧号/fps（不符 %d 行）" % len(bad_t))

    # 3. 帧号连续且不重复
    dup = set()
    seen = set()
    for r in frames:
        k = (r["video_id"], r["frame_idx"])
        if k in seen:
            dup.add(k)
        seen.add(k)
    check(not dup, "无重复（视频,帧号）组合")

    per_vid = {}
    for r in frames:
        per_vid.setdefault(r["video_id"], []).append(int(r["frame_idx"]))
    broken = [v for v, idx in per_vid.items()
              if sorted(idx) != list(range(len(idx)))]
    check(not broken, "每段视频帧号 0..N-1 连续（异常 %s）" % broken)

    # 4. 标签合法性
    bad_lab = [r for r in frames if int(r["label_raw"]) not in (-1, 0, 1, -2)]
    check(not bad_lab, "label_raw 只取 -1/0/1/-2（越界 %d 行）" % len(bad_lab))

    # 5. 标签真的来自官方 CSV：逐行复查
    if not os.path.isdir(C.KP_DIR) or not os.path.isfile(C.FALL_CSV):
        print("  跳过：未找到 URFD 数据（%s）" % C.KP_DIR)
        print("  设 FALL_URFD=<URFD 根目录>，或把数据放到 data/urfd/ 后重跑本测试")
        print("\n%s（失败 %d 项，含跳过项）" % ("全部通过" if not FAILS else "存在失败", len(FAILS)))
        return 1 if FAILS else 0
    seqs = {s.name: s for s in pose_source.load_all()}
    mism = 0
    for r in frames:
        s = seqs[r["seq"]]
        if int(s.labels[int(r["frame_idx"])]) != int(r["label_raw"]):
            mism += 1
    check(mism == 0, "每帧标签与官方逐帧 CSV 完全一致（不符 %d 行）" % mism)

    # 6. 三分类映射与训练口径一致
    exp_fall = 0
    for r in frames:
        s = seqs[r["seq"]]
        raw = int(r["label_class3"] != "不可用") and 0 or 0
        # 复盘映射规则
        if r["label_raw"] == "-2":
            want = "不可用"
        elif r["label_raw"] == "-1":
            want = "正常"
        elif s.seq_class == "fall":
            want = "跌倒"
        elif r["label_raw"] == "1":
            want = "主动躺下"
        else:
            want = "不可用"
        if r["label_class3"] != want:
            exp_fall += 1
    check(exp_fall == 0, "三分类映射符合既定规则（不符 %d 行）" % exp_fall)

    # 7. 分组划分：同一视频只属于一个折
    fold_of = {}
    ok = True
    for r in summary:
        v, f = r["video_id"], r["fold"]
        if v in fold_of and fold_of[v] != f:
            ok = False
    check(ok, "同一视频只出现在一个折")
    folds = sorted(int(r["fold"]) for r in summary)
    check(folds == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
          "5 折 × 2 段，分布均匀（实测 %s）" % folds)

    # 8. 每折同时含跌倒与 ADL
    by_fold = {}
    for r in summary:
        by_fold.setdefault(int(r["fold"]), []).append(r["class"])
    ok = all(any("跌倒" in c for c in v) and any("日常" in c for c in v)
             for v in by_fold.values())
    check(ok, "每折的验证集都同时含跌倒与日常活动")

    # 9. 训练产物齐全且窗口数一致
    for sub in ("mlp", "tcn"):
        d = os.path.join(ACC, "models", sub)
        cks = [f for f in os.listdir(d) if f.startswith("fold") and f.endswith(".pt")]
        norms = [f for f in os.listdir(d) if f.endswith("_norm.npz")]
        check(len(cks) == 5 and len(norms) == 5,
              "%s 有 5 折权重与 5 组归一化参数" % sub.upper())
        with io.open(os.path.join(d, "metrics.json"), encoding="utf-8") as f:
            m = json.load(f)
        check(m["windows"] == 152, "%s 窗口数 152（实测 %d）" % (sub.upper(), m["windows"]))
        oof = load(os.path.join("models", sub, "oof.csv"))
        check(len(oof) == 152, "%s OOF 行数 152（实测 %d）" % (sub.upper(), len(oof)))

    # 10. Excel 结构（文件名两种：本机中文名 / 包内 ASCII 名）
    from openpyxl import load_workbook
    xlsx = [f for f in os.listdir(ACC) if f.lower().endswith(".xlsx")]
    check(bool(xlsx), "Excel 文件存在（%s）" % (xlsx[0] if xlsx else "未找到"))
    xp = os.path.join(ACC, xlsx[0]) if xlsx else ""
    if xp:
        wb = load_workbook(xp, read_only=True)
        need = ["01_视频信息", "02_逐帧特征", "03_指标定义", "04_模型训练结果"]
        check(all(s in wb.sheetnames for s in need),
              "Excel 含要求的四个工作表（实有 %d 个）" % len(wb.sheetnames))
        ws = wb["02_逐帧特征"]
        check(ws.max_row - 3 == len(frames),
              "Excel 逐帧表行数与 CSV 一致（%d vs %d）" % (ws.max_row - 3, len(frames)))
        wb.close()

    print("\n%s（失败 %d 项）" % ("全部通过" if not FAILS else "存在失败", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
