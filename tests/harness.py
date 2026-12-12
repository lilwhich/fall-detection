# -*- coding: utf-8 -*-
"""统一测试骨架：PASS / FAIL / SKIP 三态 + 严格模式 + 机器可读报告。

为什么需要它
------------
早期五个测试脚本只统计 FAILS，缺权重或缺数据时直接 `return 0`，
于是「什么都没跑」和「全部跑通」在终端上长得一模一样，退出码都是 0。
这在交付前是最危险的假象：没有权重的人会以为深度推理验收过了。

用法
----
    from harness import H

    H.section("1. 模型注册表")
    H.check(cond, "注册表包含 mlp / tcn")          # PASS / FAIL
    H.skip("2~8 权重与推理", "缺少可用权重")        # SKIP（默认 critical）
    rc = H.finish()                                # 打印统计 + 写报告

退出码
------
    0  PASS（无跳过）          1  有 FAIL          2  INCOMPLETE（严格模式下有跳过）

严格模式：命令行 `--strict` 或环境变量 `FD_STRICT=1`。
非严格模式允许跳过并返回 0，但结果仍标 INCOMPLETE、报告里列出跳过项与原因，
并在终端提示「非严格模式」——不会把跳过悄悄算成通过。
"""
import io
import json
import os
import platform
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.environ.get("FD_REPORT_DIR") or os.path.join(ROOT, "output", "test_report.d")

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


def _packages():
    """只报关键依赖，缺哪个就写 None，不 import 重型包（避免拖慢测试）。"""
    import importlib.util as iu
    out = {}
    for mod, label in (("numpy", "numpy"), ("torch", "torch"), ("cv2", "opencv"),
                       ("mediapipe", "mediapipe"), ("openpyxl", "openpyxl"),
                       ("sklearn", "sklearn")):
        if iu.find_spec(mod) is None:
            out[label] = None
            continue
        try:
            m = __import__(mod)
            out[label] = getattr(m, "__version__", "unknown")
        except Exception:
            out[label] = "import-error"
    return out


class Harness(object):
    def __init__(self, module, title):
        self.module = module
        self.title = title
        self.items = []
        self.meta = {}
        self.section_name = ""
        self.t0 = time.time()
        self.strict = ("--strict" in sys.argv) or (os.environ.get("FD_STRICT") == "1")

    # ---------------- 记录 ----------------
    def section(self, name):
        self.section_name = name
        print("\n== %s ==" % name)

    def check(self, cond, msg, detail="", critical=True):
        ok = bool(cond)
        self.items.append({"name": msg, "status": PASS if ok else FAIL,
                           "detail": "" if ok else (detail or ""), "critical": critical,
                           "section": self.section_name})
        print(("  PASS  " if ok else "  FAIL  ") + msg + ("" if ok else ("（" + detail + "）" if detail else "")))
        return ok

    def skip(self, name, reason, critical=True):
        """整段测试未运行。必须在报告里留下原因，不能静默 return 0。"""
        self.items.append({"name": name, "status": SKIP, "detail": reason,
                           "critical": bool(critical), "section": self.section_name})
        print("  SKIP  " + name + "（" + reason + "）")

    def note(self, msg):
        print("        " + msg)

    def add_meta(self, key, value):
        self.meta[key] = value

    # ---------------- 统计 ----------------
    def counts(self):
        c = {PASS: 0, FAIL: 0, SKIP: 0}
        for it in self.items:
            c[it["status"]] += 1
        return c

    def critical_skips(self):
        return [it for it in self.items if it["status"] == SKIP and it["critical"]]

    def result(self):
        c = self.counts()
        if c[FAIL]:
            return FAIL
        if self.critical_skips():
            return "INCOMPLETE"
        return PASS

    # ---------------- 收尾 ----------------
    def finish(self):
        c = self.counts()
        total = len(self.items)
        cs = self.critical_skips()
        opt = [it for it in self.items if it["status"] == SKIP and not it["critical"]]

        print("\n" + "-" * 64)
        print("PASS: %d | FAIL: %d | SKIP: %d   （共 %d 项）" % (c[PASS], c[FAIL], c[SKIP], total))
        for it in self.items:
            if it["status"] != PASS:
                print("  %-4s %s：%s" % (it["status"], it["name"], it["detail"] or "无说明"))

        res = self.result()
        if res == PASS:
            print("RESULT: PASS（%s 全部执行且通过）" % self.title)
        elif res == FAIL:
            print("RESULT: FAIL（%d 项失败）" % c[FAIL])
        else:
            print("RESULT: INCOMPLETE（%d 项关键测试未运行，不能算完整验收）" % len(cs))
            if not self.strict:
                print("        非严格模式：退出码仍为 0；加 --strict 可让它失败退出")
        if opt:
            print("        另有 %d 项可选测试未运行（不影响完整性）" % len(opt))

        self._write_report(res, c)
        if res == FAIL:
            return 1
        if res == "INCOMPLETE":
            return 2 if self.strict else 0
        return 0

    def _write_report(self, res, c):
        env = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": _packages(),
            "cwd": os.getcwd(),
            "strict": self.strict,
        }
        payload = {
            "module": self.module,
            "title": self.title,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)),
            "duration_s": round(time.time() - self.t0, 2),
            "result": res,
            "complete": res == PASS,
            "totals": dict(c, total=len(self.items)),
            "env": env,
            "meta": {k: v for k, v in self.meta.items() if not k.startswith("_")},
            "items": self.items,
        }
        try:
            os.makedirs(REPORT_DIR, exist_ok=True)
            path = os.path.join(REPORT_DIR, self.module + ".json")
            with io.open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print("        报告：" + os.path.relpath(path, ROOT))
        except Exception as e:                     # 报告写不出来不能影响测试结论
            print("        报告写入失败：%s" % e)

    def crash(self, exc):
        """脚本自身异常：记为 FAIL 并保留堆栈，不要伪装成通过。"""
        tb = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        self.check(False, "测试脚本自身异常", detail=tb)
        traceback.print_exc()


H = None          # 由各脚本用 make() 创建


def make(module, title):
    global H
    H = Harness(module, title)
    return H


def synth_sequence(n=60, fps=25.0, nan_slice=None, seed=0):
    """合成一条 Sequence（随机游走的人体，髋/肩可见），供不依赖真实数据的用例使用。"""
    import numpy as np
    from dl import config as C
    from dl.data import pose_source

    rng = np.random.default_rng(seed)
    kp = np.full((n, 33, 2), 0.5, dtype=np.float32)
    for j in range(33):
        kp[:, j, 0] += 0.02 * np.sin(np.arange(n) / 7.0 + j)
        kp[:, j, 1] += 0.02 * np.cos(np.arange(n) / 9.0 + j)
    kp += rng.normal(0, 0.002, kp.shape).astype(np.float32)
    vis = np.full((n, 33), 0.9, dtype=np.float32)
    if nan_slice:
        a, b = nan_slice
        kp[a:b] = np.nan
        vis[a:b] = 0.0
    ok = np.isfinite(kp[:, :, 0]).any(axis=1)
    return pose_source.Sequence(
        name="synth", fps=fps, width=320, height=240, kp=kp, vis=vis, frame_ok=ok,
        labels=np.full(n, C.LABEL_NORMAL, dtype=np.int8), seq_class="test", fold=-1)
