# -*- coding: utf-8 -*-
"""回归测试：锁定两段课内视频的检测结果与能量门控参数。

任何改动只要让这两段视频的结论变了，就说明引入了回归。
运行:  python tests/test_regression.py [--strict]
退出码: 0 = 全部执行且通过；1 = 有失败；2 = 严格模式下有跳过

门控参数本身不依赖视频，缺视频时仍会先校验参数，再把视频结论标 SKIP。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make                         # noqa: E402
import fall_detect as fd                         # noqa: E402

# 期望结果：改动前(无门控)即为该结论，门控不得改变它
EXPECT = {
    "videos/1.mp4": {"count": 1, "t": 2.03, "routes": "B"},
    "videos/2.mp4": {"count": 1, "t": 1.08, "routes": "A"},
}

# 门控参数：改这里等于改判定标准，必须同步更新 docs/energy_gate.md
GATE = {"e_gate": True, "e_mode": "or", "e_ratio": 2.48, "e_drop": 0.235}

H = None


def check(cond, msg, detail=""):
    return H.check(cond, msg, detail)


def main():
    global H
    sys.stdout.reconfigure(encoding="utf-8")
    H = make("regression", "规则系统回归")

    H.section("1. 门控参数")
    for k, v in GATE.items():
        check(fd.CFG[k] == v, "CFG[%s] == %r（实际 %r）" % (k, v, fd.CFG[k]),
              detail="参数被改动，必须同步 docs/energy_gate.md 与 test_regression")

    H.section("2. 课内视频检测结果")
    missing = []
    for rel, exp in EXPECT.items():
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            missing.append(rel)
            continue
        R = fd.detect(path)
        ev = R["events"]
        check(len(ev) == exp["count"],
              "%s 检出 %d 次（期望 %d）" % (rel, len(ev), exp["count"]))
        if ev:
            check(abs(ev[0]["t_start"] - exp["t"]) < 0.02,
                  "%s 首次跌倒时刻 %.2fs（期望 %.2fs）" % (rel, ev[0]["t_start"], exp["t"]))
            check(exp["routes"] in ev[0]["routes"],
                  "%s 生效路线含 %s（实际 %s）" % (rel, exp["routes"], ev[0]["routes"]))
            check(ev[0].get("gate_pass") is True,
                  "%s 事件通过能量门控（ratio=%s, drop=%s）"
                  % (rel, ev[0]["energy"]["ratio"], ev[0]["energy"]["drop"]))
        check(len(R["rejected"]) == 0, "%s 无被门控否决的事件" % rel)
    for rel in missing:
        H.skip(rel + " 检测结论", "缺少输入视频（%s）" % rel)

    H.section("3. 门控开关不影响结论")
    fd.CFG["e_gate"] = False
    try:
        for rel, exp in EXPECT.items():
            path = os.path.join(ROOT, rel)
            if not os.path.exists(path):
                continue
            R = fd.detect(path)
            check(len(R["events"]) == exp["count"],
                  "关闭门控后 %s 仍为 %d 次" % (rel, exp["count"]))
    finally:
        fd.CFG["e_gate"] = True

    H.add_meta("gate", GATE)
    H.add_meta("missing_videos", missing)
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
