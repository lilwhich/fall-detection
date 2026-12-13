# -*- coding: utf-8 -*-
"""规则工具链测试：数据完整性、指标函数、阈值复原、困难负样本校验、跨工具一致性。

不依赖 torch；URFD 缓存缺失时相关项标 SKIP（不伪装通过）。

运行：  python tests/test_rule_tools.py [--strict]
退出码: 0 全部执行且通过 / 1 有失败 / 2 严格模式下有跳过（INCOMPLETE）
"""
import csv
import io
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make                                  # noqa: E402

H = None
PY = sys.executable


def check(cond, name, detail=""):
    return H.check(cond, name, detail)


def fake_seq(name, n=60, fps=30, ok=True):
    feats = [{"ok": ok, "aspect": 0.4, "hip_y": 0.5, "angle": 2.0} for _ in range(n)]
    rows = [{"t": i / fps, "aspect": 0.4, "cy": 0.5, "box": (0, 0, 20, 50), "ok": ok}
            for i in range(n)]
    return {"name": name, "fps": float(fps), "fps_b": float(fps), "feats": feats, "rows": rows}


def main():
    global H
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    H = make("rule_tools", "规则工具链")

    import rule_ablation as A

    # ---------------------------------------------------------------- 1. 完整性检查
    H.section("1. 数据集完整性检查（不静默放行）")
    seq = fake_seq("fall-01-cam0")
    gtf = {"fall-01": {i: (-1 if i < 10 else 1) for i in range(1, 61)}}
    gta = {"adl-01": {i: -1 for i in range(1, 61)}}
    data_ok = [{"seq": seq, "energy": [0.3] * len(seq["rows"]), "is_fall": True}]
    issues, st = A.audit_dataset(data_ok, gtf, gta)
    check(st["fall"] == 1 and st["adl"] == 0, "统计分母按实际读到序列计算", str(st))
    check(any("fall-02-cam0" in i for i in issues), "缺序列会被逐条列出（fall-02 缺失）")
    check(any("adl-40-cam0" in i for i in issues), "缺序列会被逐条列出（adl-40 缺失）")

    bad_len = dict(seq)
    bad_len["rows"] = seq["rows"][:30]
    issues2, _ = A.audit_dataset([{"seq": bad_len, "energy": [0.3] * 60, "is_fall": True}],
                                 gtf, gta)
    check(any("不一致" in i or "空" in i for i in issues2),
          "关键点帧数与前景帧数不一致会被报出")

    issues3, _ = A.audit_dataset([{"seq": fake_seq("adl-01-cam0"),
                                   "energy": [0.1] * 60, "is_fall": False}], {}, {})
    check(any("标注为空" in i for i in issues3), "官方标注缺失会被报出")

    issues4, _ = A.audit_dataset([{"seq": fake_seq("fall-01-cam0"),
                                   "energy": None, "is_fall": True}], gtf, gta)
    check(any("能量缓存缺失" in i for i in issues4), "能量缓存缺失会被报出")

    # ---------------------------------------------------------------- 2. 指标函数
    H.section("2. 事件级指标（score_times）")
    fall_hit = fake_seq("fall-01-cam0")
    fall_miss = fake_seq("fall-02-cam0")
    adl = fake_seq("adl-01-cam0")
    gt = {"fall-01": {i: (-1 if i < 30 else 1) for i in range(1, 61)},
          "fall-02": {i: (-1 if i < 30 else 1) for i in range(1, 61)}}
    gt_adl = {"adl-01": {i: -1 for i in range(1, 61)}}
    data = [{"seq": fall_hit, "energy": [0.3] * 60, "is_fall": True},
            {"seq": fall_miss, "energy": [0.3] * 60, "is_fall": True},
            {"seq": adl, "energy": [0.3] * 60, "is_fall": False}]
    t_on = (30 - 1) / 30.0
    times = {"fall-01-cam0": [round(t_on + 0.2, 2)],       # 窗口内 → 命中
             "fall-02-cam0": [round(t_on + 9.0, 2)],       # 窗口外 → 漏检
             "adl-01-cam0": [0.5, 1.4]}                    # 2 次误报
    r = A.score_times(data, times, gt, gt_adl)
    check(r["detected"] == 1 and r["fall_seqs"] == 2, "命中/漏检计数正确",
          "det=%d/%d" % (r["detected"], r["fall_seqs"]))
    check(r["fp_seqs"] == 1 and r["fp_events"] == 3, "ADL 误报序列与事件数正确",
          "fp_seq=%d fp_ev=%d" % (r["fp_seqs"], r["fp_events"]))
    check(r["missed"] == ["fall-02-cam0"], "漏检序列名被记录", str(r["missed"]))

    # ---------------------------------------------------------------- 3. CFG 复原
    H.section("3. 阈值覆盖后必须复原（否则后续配置被污染）")
    import fall_detect as fd
    before = {k: fd.CFG[k] for k in ("asp_wide", "b_wide", "e_ratio", "e_drop",
                                     "e_mode", "e_gate", "lie_frames", "b_wide_frames")}
    A.chain(seq, [0.3] * 60, mode="AB2", gate="and", wide=1.35, ratio=3.0, drop=0.3,
            persist=False, no_tall=True)
    after = {k: fd.CFG[k] for k in before}
    check(before == after, "chain() 退出后 CFG 与调用前一致", str(after))

    # ---------------------------------------------------------------- 4. 困难负样本校验
    H.section("4. 困难负样本清单校验")
    tmpl = os.path.join(ROOT, "docs", "hard_negatives.csv")
    p = subprocess.run([PY, os.path.join(ROOT, "tools", "check_hard_negatives.py"), tmpl],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    check(p.returncode == 1, "空模板被拒绝（exit=1）", "rc=%d" % p.returncode)
    check("清单为空" in (p.stdout or ""), "空模板给出明确原因")

    min_count = {"bend": 8, "squat": 8, "sit": 8, "kneel": 5,
                 "lie_slow": 5, "walk": 8, "occlude": 8, "fall_like": 5}
    rows = []
    for cat, n in min_count.items():
        for i in range(n):
            rows.append({"video_id": "hn-%s-%02d" % (cat, i + 1), "source": "unit-test",
                         "duration_s": "8.0", "fps": "25", "width": "640", "height": "480",
                         "category": cat, "pose_rate": "0.95", "t_begin_s": "1.0",
                         "t_end_s": "5.0", "reliability": "A",
                         "camera": "frontal-2m", "split": "test" if i == 0 else "train",
                         "note": ""})
    tmp = os.path.join(tempfile.gettempdir(), "hn_valid.csv")
    with io.open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p2 = subprocess.run([PY, os.path.join(ROOT, "tools", "check_hard_negatives.py"), tmp],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    check(p2.returncode == 0, "合规清单通过（exit=0）", (p2.stdout or "")[-120:])

    # 同一 video_id 出现在两个 split（同时构成 ID 重复）→ 必须拒绝
    dup = dict(rows[0])
    dup["split"] = "val"
    rows.append(dup)
    with io.open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p3 = subprocess.run([PY, os.path.join(ROOT, "tools", "check_hard_negatives.py"), tmp],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    out3 = p3.stdout or ""
    check(p3.returncode == 1 and ("跨 split" in out3 or "重复" in out3),
          "同视频跨 split / ID 重复会被拒绝", out3[-120:])
    os.remove(tmp)

    # ---------------------------------------------------------------- 5. 与全量数据的一致性
    H.section("5. 与 URFD 缓存的一致性（无缓存则 SKIP）")
    data_all, gtf_all, gta_all = A.load_all()
    if len(data_all) < 70:
        H.skip("规则消融 / 错误分析一致性", "URFD 缓存只有 %d/70 段（设 FALL_URFD）" % len(data_all))
    else:
        base = A.evaluate(dict(mode="AB2", gate="or"), data_all, gtf_all, gta_all)
        check(base["detected"] == 29 and base["fp_events"] == 24,
              "生产阈值复现：检出 29/30、误报事件 24",
              "det=%d fp_ev=%d" % (base["detected"], base["fp_events"]))
        p4 = subprocess.run([PY, os.path.join(ROOT, "tools", "error_analysis.py")],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
        check(p4.returncode == 0, "错误分析脚本可运行", (p4.stdout or "")[-80:])
        with io.open(os.path.join(ROOT, "output", "error_analysis.csv"),
                     encoding="utf-8-sig") as f:
            rows_ea = list(csv.DictReader(f))
        adl_ev = sum(1 for r in rows_ea if r["kind"] == "adl")
        extra_ev = sum(1 for r in rows_ea if r["kind"] == "fall_extra")
        miss = sum(1 for r in rows_ea if r["error_reason"] == "真实跌倒漏检")
        check(adl_ev + extra_ev == base["fp_events"],
              "错误分析事件总数与消融口径一致",
              "CSV=%d vs 消融=%d" % (adl_ev + extra_ev, base["fp_events"]))
        check(miss == base["fall_seqs"] - base["detected"],
              "漏检段数与消融口径一致", "CSV=%d" % miss)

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
