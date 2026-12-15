# -*- coding: utf-8 -*-
"""事件关联与导出正确性（Commit 1）：T1–T13、帧边界、形态段、融合窗边界。

只用合成 fixture 驱动 demo_export.export_events / fall_detect.fuse_events，
真实视频只做「结构一致性」断言（不写死 fall_count / t，数值走 T-R1 人工审核）。
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make                       # noqa: E402
import fall_detect as fd                        # noqa: E402
import demo_export as de                        # noqa: E402

H = None
FPS = 30.0


def check(cond, msg, detail=""):
    return H.check(cond, msg, detail)


def raw(eid, frame_idx, route, fps=FPS):
    return {"id": eid, "route": route,
            "t_start": round(frame_idx / fps, 2),
            "t_confirmed": round((frame_idx + 2) / fps, 2),
            "t_start_idx": int(frame_idx), "t_confirmed_idx": int(frame_idx + 2)}


def cluster(cid, members, routes="A"):
    ts = min(m["t_start"] for m in members)
    return {"id": cid, "t_start": ts, "t_confirmed": ts, "routes": routes,
            "members": [{"id": m["id"], "route": m["route"],
                         "t_start_idx": m["t_start_idx"],
                         "t_confirmed_idx": m["t_confirmed_idx"]} for m in members]}


def make_frames(n, seeds=(), fps=FPS):
    """生成 n 帧，默认站立；seeds=[(s,e)] 的区间设为倒地宽高比。"""
    fr = []
    for i in range(n):
        asp = 0.5
        for s, e in seeds:
            if s <= i <= e:
                asp = 1.5
        fr.append({"idx": i, "t": round(i / fps, 2), "asp": asp,
                   "hip": 0.5, "ang": 2.0, "state": "倒地" if asp > 1.2 else "站立/行走"})
    return fr


def make_seg(s, e, fps=FPS):
    return {"label": "倒地", "start": round(s / fps, 2), "end": round(e / fps, 2),
            "start_idx": int(s), "end_idx": int(e)}


def run_export(segs, frames, raw_all, kept, rejected, fps=FPS):
    return de.export_events(segs, frames, raw_all, kept, rejected, fps)


def clusters_of(items):
    return sorted([x.get("cluster") for x in items])


def main():
    global H
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    H = make("event_link", "事件关联与导出")

    # ------------------------------------------------------------ 1. T1–T9
    H.section("1. 门控结果与簇成员关联（T1–T9）")
    n = 200
    fps = FPS
    # 段 f0 对齐到 82 帧(≈2.73s)：最近原始事件是 B@84
    segs = [make_seg(82, 95)]
    fr = make_frames(n, [(82, 95)])
    A, B = raw("A0", 60, "A"), raw("B0", 84, "B")
    F0 = cluster("F0", [A, B], "A+B")

    ev, rj, _ = run_export(segs, fr, [A, B], [], [F0])
    check(ev == [] and len(rj) == 1 and rj[0]["gate"] == "否决"
          and rj[0]["t"] == 2.00 and rj[0]["label"] == "疑似跌倒",
          "T1 被门控否决的簇只进 rejected（无 events、t=2.00）", str((ev, rj)))

    ev, rj, _ = run_export(segs, fr, [A, B], [F0], [])
    check(len(ev) == 1 and ev[0]["gate"] == "通过" and ev[0]["t"] == 2.00 and rj == [],
          "T2 通过门控的簇只进 events（t=2.00、fall_count=1）", str((ev, rj)))

    # 两个相邻倒地子段各自命中同簇不同成员 -> 全局去重 1 条
    segs2 = [make_seg(63, 70), make_seg(82, 95)]
    fr2 = make_frames(n, [(63, 70), (82, 95)])
    ev, rj, _ = run_export(segs2, fr2, [A, B], [F0], [])
    check(len(ev) == 1 and ev[0]["cluster"] == "F0" and ev[0].get("rule") is None,
          "T3 两个子段命中同一簇只导出 1 条（不产生形态重复）", str(ev))

    # 顺序无关：交换成员顺序仍按簇输出
    Fr = cluster("F0", [B, A], "A+B")
    ev_r, _, _ = run_export(segs2, fr2, [B, A], [Fr], [])
    check(len(ev_r) == 1 and ev_r[0]["cluster"] == "F0",
          "T4 成员顺序不同结果一致（仍 1 条）", str(ev_r))

    # 单路触发
    Aonly = cluster("F0", [raw("A0", 63, "A")], "A")
    ev_a, _, _ = run_export([make_seg(63, 70)], make_frames(n, [(63, 70)]),
                            [raw("A0", 63, "A")], [Aonly], [])
    check(len(ev_a) == 1 and ev_a[0]["route"] == "A" and ev_a[0]["cluster"] == "F0",
          "T5a 仅 A 路触发仍正常导出 1 条", str(ev_a))
    Bonly = cluster("F0", [raw("B0", 63, "B")], "B")
    ev_b, _, _ = run_export([make_seg(63, 70)], make_frames(n, [(63, 70)]),
                            [raw("B0", 63, "B")], [Bonly], [])
    check(len(ev_b) == 1 and ev_b[0]["route"] == "B", "T5b 仅 B 路触发仍正常导出 1 条", str(ev_b))

    # A/B 相距 1.5s（超过 1s 融合窗）为两个簇
    A6, B6 = raw("A0", 60, "A"), raw("B0", 105, "B")
    F6a, F6b = cluster("F0", [A6], "A"), cluster("F1", [B6], "B")
    ev, rj, _ = run_export([make_seg(60, 70), make_seg(105, 115)],
                           make_frames(n, [(60, 70), (105, 115)]),
                           [A6, B6], [F6a, F6b], [])
    check(clusters_of(ev) == ["F0", "F1"] and rj == [],
          "T6 相距 1.5s 的两簇各自导出（2 条）", str(ev))

    # 多事件：通过 / 否决 / 通过
    raws = [raw("A0", 30, "A"), raw("A1", 90, "A"), raw("A2", 150, "A")]
    cls = [cluster("F0", [raws[0]], "A"), cluster("F1", [raws[1]], "A"),
           cluster("F2", [raws[2]], "A")]
    ev, rj, _ = run_export([make_seg(30, 40), make_seg(90, 100), make_seg(150, 160)],
                           make_frames(n, [(30, 40), (90, 100), (150, 160)]),
                           raws, [cls[0], cls[2]], [cls[1]])
    check(len(ev) == 2 and len(rj) == 1 and rj[0]["cluster"] == "F1",
          "T7 三簇：2 通过 + 1 否决，去重与去向正确", str((ev, rj)))

    # 纯形态段
    ev, rj, _ = run_export([make_seg(66, 75)], make_frames(n, [(66, 75)]), [], [], [])
    check(len(ev) == 1 and ev[0]["gate"] == "未参与" and ev[0]["rule"] == "morphology"
          and ev[0]["cluster"] is None,
          "T8 无原始事件的纯形态段导出 1 条形态事件", str(ev))

    # 兜底：簇存在但所有段都不命中
    segs_none = [{"label": "站立/行走", "start": 0.0, "end": 2.0, "start_idx": 0, "end_idx": 60}]
    ev, _, _ = run_export(segs_none, make_frames(80, [(0, 10)]),
                          [A], [cluster("F0", [A], "A")], [])
    check(len(ev) == 1 and ev[0]["cluster"] == "F0" and "状态机触发" in ev[0]["detail"],
          "T9 未被任何倒地子段命中的簇由兜底补出一次", str(ev))

    # ------------------------------------------------------------ 2. 边界/归属
    H.section("2. 帧索引命中边界与唯一归属（T-H1~H4）")
    s_f0 = 60
    for diff, hit in ((23, True), (24, False), (25, False)):
        e = raw("A0", s_f0 - diff, "A")
        c = cluster("F0", [e], "A")
        ev, _, _ = run_export([make_seg(60, 70)], make_frames(n, [(60, 70)]), [e], [c], [])
        if hit:
            ok = len(ev) == 1 and ev[0]["cluster"] == "F0" and ev[0].get("rule") is None
        else:
            ok = (len(ev) == 2 and any(x["cluster"] == "F0" for x in ev)
                  and any(x.get("rule") == "morphology" for x in ev))
        check(ok, "T-H1 帧差 %d@30fps（%.4fs）命中=%s（严格 < 0.8s）" % (diff, diff / fps, hit), str(ev))

    # 唯一归属：两段 f0=60/69，事件 idx=64 只归 60
    e = raw("A0", 64, "A")
    ev, _, _ = run_export([make_seg(60, 66), make_seg(69, 76)],
                           make_frames(n, [(60, 66), (69, 76)]),
                           [e], [cluster("F0", [e], "A")], [])
    check(len([x for x in ev if x["cluster"] == "F0"]) == 1
          and len([x for x in ev if x.get("rule") == "morphology"]) == 1
          and ev[0]["t"] == round(64 / fps, 2),
          "T-H2 事件只归最近子段 f0=60，另一空段仍是形态事件", str(ev))

    # 改变 t_confirmed_idx 不影响归属
    e1 = raw("A0", 64, "A"); e2 = dict(e1, t_confirmed_idx=120, t_confirmed=4.0)
    c1 = cluster("F0", [e1], "A"); c2 = cluster("F0", [e2], "A")
    ev1, _, _ = run_export([make_seg(60, 70)], make_frames(n, [(60, 70)]), [e1], [c1], [])
    ev2, _, _ = run_export([make_seg(60, 70)], make_frames(n, [(60, 70)]), [e2], [c2], [])
    check(ev1 == ev2, "T-H3 t_confirmed_idx 变化不改变归属/导出", str((ev1, ev2)))

    # 平局归较早段：f0=60/68 事件 64
    e = raw("A0", 64, "A")
    ev, _, _ = run_export([make_seg(60, 66), make_seg(68, 76)],
                           make_frames(n, [(60, 66), (68, 76)]),
                           [e], [cluster("F0", [e], "A")], [])
    check(len(ev) == 2 and ev[0].get("cluster") == "F0" and ev[1].get("rule") == "morphology"
          and ev[0]["evidence"].find("宽高比") >= 0,
          "T-H4 等距归属较早子段（60），后段为形态事件", str(ev))

    # ------------------------------------------------------------ 3. 帧索引切段
    H.section("3. build_segments 帧索引最短片段（T-S1）")
    frs = []
    for i in range(40):
        st = "倒地" if 10 <= i <= 15 else "站立/行走"   # 跨度 5 帧 = 0.167s < 0.20s
        frs.append({"idx": i, "t": round(i / fps, 2), "state": st, "asp": 1.5 if st == "倒地" else 0.5})
    segs = de.build_segments(frs, fps)
    check(not any(s["label"] == "倒地" for s in segs),
          "T-S1a 跨度 5 帧（0.167s）被帧索引过滤掉", str(segs))
    frs = []
    for i in range(40):
        st = "倒地" if 10 <= i <= 16 else "站立/行走"   # 跨度 6 帧 = 0.20s 保留
        frs.append({"idx": i, "t": round(i / fps, 2), "state": st, "asp": 1.5 if st == "倒地" else 0.5})
    segs = de.build_segments(frs, fps)
    down = [s for s in segs if s["label"] == "倒地"]
    check(len(down) == 1 and down[0]["start_idx"] == 10 and down[0]["end_idx"] == 16,
          "T-S1b 跨度 6 帧（0.20s，等号）保留且 start_idx/end_idx 正确", str(down))

    # label_states 产出 idx
    frames = de.label_states([{"t": 0.0, "ok": True, "aspect": 0.5, "hip_y": 0.5, "angle": 2.0}] * 5,
                             [0.5] * 5, [0.5] * 5, [2.0] * 5,
                             [{"aspect": 0.5, "cy": 0.5, "ok": True}] * 5,
                             [0.5] * 5, [0.5] * 5, fps, [0.1] * 5)
    check([f.get("idx") for f in frames] == [0, 1, 2, 3, 4],
          "T-S1c label_states 每帧带连续 idx", str([f.get("idx") for f in frames]))

    # ------------------------------------------------------------ 4. 形态/中断/簇去重
    H.section("4. 形态段与跨段同簇（T-M1~M3、T-CL1）")
    ev, _, _ = run_export([make_seg(66, 75)], make_frames(n, [(66, 75)]), [], [], [])
    check(len(ev) == 1 and ev[0]["rule"] == "morphology", "T-M1 纯形态单段 1 条", str(ev))

    ev, _, _ = run_export([make_seg(66, 78), make_seg(79, 87)],
                           make_frames(n, [(66, 78), (79, 87)]),
                           [raw("A0", 66, "A")], [cluster("F0", [raw("A0", 66, "A")], "A")], [])
    check(len(ev) == 2 and sorted(str(x.get("cluster")) for x in ev) == ["F0", "None"],
          "T-M2 簇子段+紧邻纯形态子段：按 v4 输出 2 条（记录为待人工判断候选）", str(ev))

    A = raw("A0", 70, "A"); B = raw("B0", 79, "B")
    F = cluster("F0", [A, B], "A+B")
    ev, _, _ = run_export([make_seg(66, 75), make_seg(77, 87)],
                           make_frames(n, [(66, 75), (77, 87)]),
                           [A, B], [F], [])
    check(len(ev) == 1 and ev[0]["cluster"] == "F0",
          "T-M3 同簇成员落到两个中断子段仍只 1 条", str(ev))

    raws = [raw("A0", 63, "A"), raw("B0", 82, "B"), raw("A1", 90, "A"), raw("B1", 111, "B"),
            raw("A2", 150, "A")]
    F0 = cluster("F0", [raws[0], raws[1]], "A+B")
    F1 = cluster("F1", [raws[2], raws[3]], "A+B")
    F2 = cluster("F2", [raws[4]], "A")
    ev, rj, _ = run_export([make_seg(63, 70), make_seg(82, 90), make_seg(90, 100),
                             make_seg(111, 120)],
                            make_frames(n, [(63, 70), (82, 100), (111, 120)]),
                            raws, [F0, F2], [F1])
    check(len(ev) == 2 and clusters_of(ev) == ["F0", "F2"]
          and len(rj) == 1 and rj[0]["cluster"] == "F1"
          and "否决" not in [x.get("gate") for x in ev],
          "T-CL1 同簇多段只一次；kept/rejected 去向分离；兜底补 F2", str((ev, rj)))

    # 人工构造：导出模块不合并不同簇（T-F1/F2，仅导出单测）
    e1, e2 = raw("A0", 60, "A"), raw("B0", 68, "B")
    ev, _, _ = run_export([make_seg(60, 65), make_seg(68, 75)],
                           make_frames(n, [(60, 65), (68, 75)]),
                           [e1, e2],
                           [cluster("F0", [e1], "A"), cluster("F1", [e2], "B")], [])
    check(len(ev) == 2 and clusters_of(ev) == ["F0", "F1"],
          "T-F1 两个不同簇相邻子段各自保留", str(ev))
    e1, e2 = raw("A0", 60, "A"), raw("B0", 68, "B")
    ev, _, _ = run_export([make_seg(60, 65), make_seg(68, 75)],
                           make_frames(n, [(60, 65), (68, 75)]),
                           [e1, e2],
                           [cluster("F0", [e1], "A"), cluster("F1", [e2], "B")], [])
    check(len(ev) == 2 and clusters_of(ev) == ["F0", "F1"],
          "T-F2（导出模块人工构造簇单测，仅验证不按时间误删不同簇）", str(ev))

    # ------------------------------------------------------------ 5. 融合窗
    H.section("5. 真实 fuse_events 融合窗边界（T-W1/W2）")
    def ev(route, i, fid):
        return {"id": fid, "route": route, "t_start": i, "t_confirmed": i + 0.1,
                "t_start_idx": int(round(i * FPS)), "t_confirmed_idx": int(round(i * FPS)) + 3}
    f1 = fd.fuse_events([ev("A", 2.00, "A0")], [ev("B", 2.99, "B0")])
    f2 = fd.fuse_events([ev("A", 2.00, "A0")], [ev("B", 3.00, "B0")])
    check(len(f1) == 1 and f1[0]["routes"] == "A+B" and len(f1[0]["members"]) == 2,
          "T-W1a 相隔 0.99s 融为 1 簇（成员 2）", str(f1))
    check(len(f2) == 2 and all("members" in x and "id" in x for x in f2),
          "T-W1b 相隔 1.00s（严格 <）不融合，2 簇", str(f2))
    f3 = fd.fuse_events([ev("A", 2.00, "A0")], [ev("B", 2.60, "B0")])
    f3 = fd.fuse_events([ev("A", 2.00, "A0"), ev("B", 3.20, "B0")] +
                        [ev("A", 2.60, "A1")], [])
    check(len(f3) == 2, "T-W2 链式 0.6s 间隔现状产生 2 簇（既有算法局限，锁定现状）", str(f3))

    # ------------------------------------------------------------ 6. 异常 fail-closed
    H.section("6. 关联异常 fail-closed 与错误落盘（T12/T13）")
    r_all = [raw("A0", 60, "A"), raw("B0", 84, "B")]
    F_part = cluster("F0", [r_all[0]], "A")   # 漏了 B0 成员
    try:
        run_export([make_seg(82, 95)], make_frames(n, [(82, 95)]), r_all, [F_part], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "B0" in str(e); det = str(e)
    check(ok, "T12 原始事件不在任何融合簇成员中 → EventLinkError", det)

    try:
        no_id = dict(r_all[0]); no_id.pop("id")
        run_export([make_seg(60, 70)], make_frames(n, [(60, 70)]), [no_id], [], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "缺少 id" in str(e); det = str(e)
    check(ok, "T13a 原始事件缺 id → EventLinkError", det)

    try:
        c_nomem = {"id": "F0", "t_start": 2.0, "t_confirmed": 2.0, "routes": "A"}
        run_export([make_seg(60, 70)], make_frames(n, [(60, 70)]), [raw("A0", 60, "A")], [c_nomem], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "members" in str(e); det = str(e)
    check(ok, "T13b 融合簇缺 members → EventLinkError", det)

    # run() fail-closed：不覆盖已有 JSON、不产生 .tmp、错误追加 jsonl
    tmpd = tempfile.mkdtemp(prefix="fd_link_")
    old_cwd = os.getcwd()
    old_errlog = de.ERR_LOG
    old_export = de.export_events
    try:
        outdir = os.path.join(tmpd, "out")
        os.makedirs(outdir)
        target = os.path.join(outdir, "2.json")
        with open(target, "w", encoding="utf-8") as f:
            f.write('{"keep":true}')
        before = open(target, "rb").read()
        logp = os.path.join(tmpd, "err.jsonl")
        de.ERR_LOG = logp
        def boom(*a, **k):
            raise de.EventLinkError("模拟关联异常: A9")
        de.export_events = boom
        try:
            de.run("videos/2.mp4", outdir)
            raised = False
        except de.EventLinkError:
            raised = True
        after = open(target, "rb").read()
        check(raised and before == after and not os.path.exists(target + ".tmp"),
              "T12b run 遇 EventLinkError：原 JSON 字节不变、无临时文件", "raised=%s" % raised)
        recs = [json.loads(l) for l in open(logp, encoding="utf-8")] if os.path.exists(logp) else []
        check(len(recs) == 1 and "A9" in recs[0]["message"] and recs[0]["name"] == "2",
              "T13c 错误写 event_link_errors.jsonl（含 missing id 与视频名）", str(recs))
    finally:
        de.export_events = old_export
        de.ERR_LOG = old_errlog
        os.chdir(old_cwd)
        shutil.rmtree(tmpd, ignore_errors=True)

    # ------------------------------------------------------------ 7. 入口全局完整性
    H.section("7. export_events 入口全局完整性校验（含不命中倒地段的事件）")
    seg_hit = [make_seg(82, 95)]
    fr_hit = make_frames(n, [(82, 95)])
    A_hit = raw("A0", 84, "A")             # 命中 f0=82（帧差 2 < 24）
    orphan = raw("A9", 10, "A")            # 距 f0=82 为 72 帧（2.4s），不命中任何倒地子段
    F_hit = cluster("F0", [A_hit], "A")

    try:
        run_export(seg_hit, fr_hit, [A_hit, orphan], [F_hit], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "A9" in str(e) and getattr(e, "missing_id", None) == "A9"; det = str(e)
    check(ok, "T-I1 不命中任何倒地段的孤立原始事件被移出 members → EventLinkError", det)

    try:
        run_export([], fr_hit, [A_hit, orphan], [cluster("F0", [A_hit], "A")], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "A9" in str(e); det = str(e)
    check(ok, "T-I2 空段/无命中场景仍执行入口覆盖校验 → EventLinkError", det)

    try:
        run_export(seg_hit, fr_hit, [A_hit, dict(A_hit)], [F_hit], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "重复" in str(e); det = str(e)
    check(ok, "T-I3 原始事件 id 重复 → EventLinkError", det)

    try:
        run_export(seg_hit, fr_hit, [A_hit], [cluster("F0", [A_hit, A_hit], "A")], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "成员 id 重复" in str(e); det = str(e)
    check(ok, "T-I4 同一簇内 member id 重复 → EventLinkError", det)

    B_hit = raw("B0", 84, "B")
    try:
        run_export(seg_hit, fr_hit, [A_hit, B_hit],
                   [cluster("F0", [A_hit], "A")],
                   [cluster("F1", [A_hit], "A")])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "成员 id 重复" in str(e); det = str(e)
    check(ok, "T-I5 跨簇重复 member id → EventLinkError", det)

    try:
        run_export(seg_hit, fr_hit, [A_hit, B_hit],
                   [cluster("F0", [A_hit], "A"), cluster("F0", [B_hit], "B")], [])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "融合簇 id 重复" in str(e); det = str(e)
    check(ok, "T-I6 kept 内重复 cluster id → EventLinkError", det)

    try:
        run_export(seg_hit, fr_hit, [A_hit, B_hit],
                   [cluster("F0", [A_hit], "A")],
                   [cluster("F0", [B_hit], "B")])
        ok = False; det = "未抛异常"
    except de.EventLinkError as e:
        ok = "交叉" in str(e); det = str(e)
    check(ok, "T-I7 kept/rejected 簇交叉（同 cluster id）→ EventLinkError", det)

    # 对照：孤立事件若仍在 members 中，入口校验通过（不因不命中而报错）
    ev, rj, _ = run_export(seg_hit, fr_hit, [A_hit, orphan],
                           [cluster("F0", [A_hit, orphan], "A")], [])
    check(len(ev) == 1 and ev[0]["cluster"] == "F0" and rj == [],
          "T-I8 对照：孤立事件保留在 members 中时校验通过，只按簇导出 1 条", str((ev, rj)))

    # ------------------------------------------------------------ 8. 真实视频结构一致性（不写死数值）
    H.section("8. 真实视频导出结构一致性（T11，不预设 fall_count/t）")
    v2 = os.path.join(ROOT, "videos", "2.mp4")
    if not os.path.exists(v2):
        H.skip("T11 真实视频导出", "缺少 videos/2.mp4")
    else:
        tmpd = tempfile.mkdtemp(prefix="fd_t11_")
        try:
            out = de.run(v2, tmpd)
            d = json.load(open(out, encoding="utf-8"))
            check(d.get("fall_count") == len(d.get("events", [])),
                  "T11a fall_count == len(events)（实际 %s / %s）"
                  % (d.get("fall_count"), len(d.get("events", []))))
            check(all(e.get("gate") != "否决" for e in d.get("events", [])),
                  "T11b events 中无 gate=否决")
            cl = [e.get("cluster") for e in d.get("events", []) if e.get("cluster")]
            check(len(cl) == len(set(cl)), "T11c 非空 cluster 唯一", str(cl))
            check(all(e.get("label") == "疑似倒地" for e in d.get("rejected", [])),
                  "T11d rejected 全部 label=疑似倒地")
            check("integrity_errors" not in json.dumps(d, ensure_ascii=False),
                  "T11e 导出 JSON 不夹带错误字段")
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)

    # 一致性汇总断言（T10 合成）
    H.section("9. 导出一致性（T10）")
    ev, rj, _ = run_export([make_seg(30, 40), make_seg(90, 100)],
                           make_frames(n, [(30, 40), (90, 100)]),
                           [raw("A0", 30, "A"), raw("A1", 90, "A")],
                           [cluster("F0", [raw("A0", 30, "A")], "A")],
                           [cluster("F1", [raw("A1", 90, "A")], "A")])
    check(len(ev) == 1 and len(rj) == 1 and all(x.get("label") == "疑似跌倒" for x in rj)
          and all(x.get("gate") != "否决" for x in ev),
          "T10 合成导出：kept/rejected 标签与 gate 一致", str((ev, rj)))

    return H.finish()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        if H is not None:
            H.crash(exc); sys.exit(H.finish())
        raise
