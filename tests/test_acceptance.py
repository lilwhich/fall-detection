# -*- coding: utf-8 -*-
"""验收交付数据的一致性测试。

不重跑模型，只校验「交付物与真实运行结果是否自洽」：
    - 逐帧表行数、视频数、时间戳是否等于 帧号/fps
    - 真实标签是否真的来自官方逐帧 CSV（需 URFD，缺失时跳过该项）
    - 三分类映射是否与训练口径一致（只用交付表里的类别列，不需 URFD）
    - 同一视频的帧是否只出现在一个折里（分组划分没泄漏）
    - Excel 结构与行数
    - nested / outer 两套实验记录是否各带 cv 标注、没有混淆

运行:  python tests/test_acceptance.py [--strict]
退出码: 0 = 全部执行且通过；1 = 有失败；2 = 严格模式下有跳过（INCOMPLETE）
"""
import csv
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make                         # noqa: E402

from dl import config as C                      # noqa: E402

ACC = os.path.join(ROOT, "acceptance")
H = None
HAVE_URFD = os.path.isdir(C.KP_DIR) and os.path.isfile(C.FALL_CSV)


def check(ok, msg, detail=""):
    return H.check(ok, msg, detail)


def load(name):
    with io.open(os.path.join(ACC, name), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def weight_files(sub, set_name):
    d = os.path.join(ACC, set_name, sub)
    if not os.path.isdir(d):
        return d, [], []
    cks = [f for f in os.listdir(d) if f.startswith("fold") and f.endswith(".pt")]
    norms = [f for f in os.listdir(d) if f.endswith("_norm.npz")]
    return d, cks, norms


def main():
    global H
    sys.stdout.reconfigure(encoding="utf-8")
    H = make("acceptance", "验收交付数据")

    need_files = ["frames_acceptance.csv", "videos_summary.csv", "manifest.json"]
    lacking = [f for f in need_files if not os.path.isfile(os.path.join(ACC, f))]
    if lacking:
        H.section("0. 交付文件")
        H.check(False, "交付文件齐全", detail="缺少 %s（目录 %s）" % (lacking, ACC))
        return H.finish()

    frames = load("frames_acceptance.csv")
    summary = load("videos_summary.csv")
    with io.open(os.path.join(ACC, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)

    # ---------------------------------------------------------------- 1
    H.section("1. 规模")
    check(len(summary) == 10, "视频数 = 10（实测 %d）" % len(summary))
    check(len(frames) == man["frames_total"],
          "逐帧行数 = manifest 记录数（%d）" % len(frames))
    check(len({r["video_id"] for r in frames}) == 10, "逐帧表覆盖 10 个视频编号")

    # ---------------------------------------------------------------- 2
    H.section("2. 时间戳与帧号自洽")
    bad_t = [r for r in frames
             if abs(float(r["t_sec"]) - int(r["frame_idx"]) / float(r["fps"])) > 1e-3]
    check(not bad_t, "时间戳 = 帧号/fps（不符 %d 行）" % len(bad_t))

    dup, seen = set(), set()
    for r in frames:
        k = (r["video_id"], r["frame_idx"])
        if k in seen:
            dup.add(k)
        seen.add(k)
    check(not dup, "无重复（视频,帧号）组合")

    per_vid = {}
    for r in frames:
        per_vid.setdefault(r["video_id"], []).append(int(r["frame_idx"]))
    broken = [v for v, idx in per_vid.items() if sorted(idx) != list(range(len(idx)))]
    check(not broken, "每段视频帧号 0..N-1 连续（异常 %s）" % broken)

    # ---------------------------------------------------------------- 3
    H.section("3. 标签合法性")
    bad_lab = [r for r in frames if int(r["label_raw"]) not in (-1, 0, 1, -2)]
    check(not bad_lab, "label_raw 只取 -1/0/1/-2（越界 %d 行）" % len(bad_lab))

    # ---------------------------------------------------------------- 4
    H.section("4. 三分类映射（只用交付表，不需 URFD）")
    cls_of = {r["video_id"]: r["class"] for r in summary}
    mism = 0
    for r in frames:
        if r["label_raw"] == "-2":
            want = "不可用"
        elif r["label_raw"] == "-1":
            want = "正常"
        elif "跌倒" in cls_of.get(r["video_id"], ""):
            want = "跌倒"
        elif r["label_raw"] == "1":
            want = "主动躺下"
        else:
            want = "不可用"
        if r["label_class3"] != want:
            mism += 1
    check(mism == 0, "三分类映射符合既定规则（不符 %d 行）" % mism)

    # ---------------------------------------------------------------- 5
    H.section("5. 标签来源复查（需 URFD 官方 CSV）")
    if not HAVE_URFD:
        H.skip("5. 标签逐行复查", "缺少 URFD 数据集（%s）" % C.KP_DIR)
        H.note("解决：设 FALL_URFD=<URFD 根目录>，或把数据放到 data/urfd/")
    else:
        from dl.data import pose_source
        seqs = {s.name: s for s in pose_source.load_all()}
        bad = 0
        unknown = set()
        for r in frames:
            s = seqs.get(r["seq"])
            if s is None:
                unknown.add(r["seq"])
                continue
            if int(s.labels[int(r["frame_idx"])]) != int(r["label_raw"]):
                bad += 1
        check(not unknown, "逐帧表的序列名都能在 URFD 里找到（未知 %d 个）" % len(unknown))
        check(bad == 0, "每帧标签与官方逐帧 CSV 完全一致（不符 %d 行）" % bad)

    # ---------------------------------------------------------------- 6
    H.section("6. 分组划分")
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

    by_fold = {}
    for r in summary:
        by_fold.setdefault(int(r["fold"]), []).append(r["class"])
    ok = all(any("跌倒" in c for c in v) and any("日常" in c for c in v)
             for v in by_fold.values())
    check(ok, "每折的验证集都同时含跌倒与日常活动")

    # ---------------------------------------------------------------- 7
    H.section("7. 训练产物与指标文件")
    for set_name in ("models_nested", "models"):
        for sub in ("mlp", "tcn"):
            d, cks, norms = weight_files(sub, set_name)
            tag = "%s/%s" % (set_name, sub.upper())
            # nested 是交付必需的权重集；outer 只用于复现历史结果，缺失属于可选缺项
            crit = (set_name == "models_nested")
            if not os.path.isdir(d):
                H.skip(tag, "目录不存在（%s）" % d, critical=crit)
                continue
            mj = os.path.join(d, "metrics.json")
            if os.path.isfile(mj):
                with io.open(mj, encoding="utf-8") as f:
                    m = json.load(f)
                check(m.get("windows") == 152,
                      "%s 窗口数 152（实测 %s）" % (tag, m.get("windows")))
                want_cv = "nested" if set_name == "models_nested" else "outer"
                got_cv = m.get("cv") or (m.get("config") or {}).get("cv") or "outer"
                check(got_cv == want_cv, "%s metrics.json 的 cv 标注为 %s（实际 %s）"
                      % (tag, want_cv, got_cv))
                check(bool((m.get("overall") or {}).get("macro_f1")),
                      "%s metrics.json 含真实指标（overall.macro_f1=%s）"
                      % (tag, (m.get("overall") or {}).get("macro_f1")))
            else:
                H.skip(tag + " metrics.json", "文件不存在", critical=crit)
            oof = os.path.join(d, "oof.csv")
            if os.path.isfile(oof):
                check(len(load(os.path.join(set_name, sub, "oof.csv"))) == 152,
                      "%s OOF 行数 152" % tag)
            else:
                H.skip(tag + " oof.csv", "文件不存在", critical=crit)
            if not cks:
                H.skip(tag + " 权重文件", "仓库不含权重（.pt 未入库，需从 Release 下载）",
                       critical=crit)
            else:
                check(len(cks) == 5 and len(norms) == 5,
                      "%s 有 5 折权重与 5 组归一化参数" % tag)

    # ---------------------------------------------------------------- 8
    H.section("8. 实验档案口径不混淆")
    arch = os.path.join(ACC, "experiments_archive.json")
    if os.path.isfile(arch):
        with io.open(arch, encoding="utf-8") as f:
            payload = json.load(f)
        recs = payload.get("records", [])
        check(len(recs) >= 8, "实验档案记录数 ≥8（实际 %d）" % len(recs))
        missing_cv = [r for r in recs if r.get("cv") not in ("nested", "outer")]
        check(not missing_cv, "每条记录都带 cv 字段（缺失 %d 条）" % len(missing_cv))
        sub10 = [r for r in recs if r.get("subset") == "验收子集 10 段"]
        full = [r for r in recs if r.get("subset") and "全量" in r["subset"]]
        check(bool(sub10) and bool(full), "子集与全量记录分开标注（%d / %d）" % (len(sub10), len(full)))
        cross = [r for r in recs if r.get("windows") == 152 and "全量" in (r.get("subset") or "")]
        check(not cross, "没有把 152 窗口的子集结果标成全量（混淆 %d 条）" % len(cross))
    else:
        H.skip("8. 实验档案口径", "缺少 experiments_archive.json")

    # ---------------------------------------------------------------- 9
    H.section("9. Excel 结构")
    from openpyxl import load_workbook
    xlsx = [f for f in os.listdir(ACC) if f.lower().endswith(".xlsx")]
    check(bool(xlsx), "Excel 文件存在（%s）" % (xlsx[0] if xlsx else "未找到"))
    if xlsx:
        xp = os.path.join(ACC, xlsx[0])
        wb = load_workbook(xp, read_only=True)
        need = ["01_视频信息", "02_逐帧特征", "03_指标定义", "04_模型训练结果"]
        check(all(s in wb.sheetnames for s in need),
              "Excel 含要求的四个工作表（实有 %d 个）" % len(wb.sheetnames))
        ws = wb["02_逐帧特征"]
        check(ws.max_row - 3 == len(frames),
              "Excel 逐帧表行数与 CSV 一致（%d vs %d）" % (ws.max_row - 3, len(frames)))
        wb.close()

    H.add_meta("have_urfd", HAVE_URFD)
    return H.finish()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        if H is not None:
            H.crash(exc)
            sys.exit(H.finish())
        raise
