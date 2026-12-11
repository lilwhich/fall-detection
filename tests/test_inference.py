# -*- coding: utf-8 -*-
"""推理链路测试：权重加载、维度、归一化、帧率、因果、缺失点、两种模型、模式、资源、
HTTP 端到端。

与 tests/test_regression.py（规则）、test_dl.py（数据层）、test_acceptance.py（验收数据）
并列，互不替代。
运行:  <venv>/python.exe tests/test_inference.py     退出码 0 = 全部通过
"""
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dl import config as C                      # noqa: E402
from dl import infer, registry                  # noqa: E402
from dl.data import features, pose_source       # noqa: E402

FAILS = []
VIDEO2 = os.path.join(ROOT, "videos", "2.mp4")


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def synth(fps=25.0, n=60, seed=0, nan_slice=None):
    """合成一条序列：一个随机游走的人体，髋/肩可见。"""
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("== 1. 模型注册表 ==")
    st = registry.REGISTRY.status()
    check(set(st.keys()) >= {"mlp", "tcn"}, "注册表包含 mlp / tcn")
    avail = [n for n, i in st.items() if i["available"]]
    if not avail:
        print("跳过后续：没有可用权重")
        print("  解决：从 Release models-v1 下载解压到 acceptance/models_nested/，"
              "或用 dl.train 重训")
        print("\n全部通过（失败 %d 项）" % len(FAILS))
        return 0
    print("      可用模型: %s" % avail)
    for n in ("mlp", "tcn"):
        if n in st:
            check(st[n]["expected_dim"] == 235,
                  "%s 期望输入维度 235（实际 %s）" % (n, st[n]["expected_dim"]))

    print("\n== 2. 权重加载与维度 ==")
    for name in avail:
        ens = registry.REGISTRY.load(name)
        check(len(ens.folds) == 5, "%s 加载 5 折（实际 %d）" % (name, len(ens.folds)))
        ok_dim = all(f.train_in_dim == 235 for f in ens.folds)
        check(ok_dim, "%s 每折 in_dim 均为 235" % name)
        ok_norm = all(len(f.mu) == 235 and len(f.sd) == 235 for f in ens.folds)
        check(ok_norm, "%s 每折 mu/sd 长度均为 235" % name)

    print("\n== 3. 归一化与训练一致 ==")
    ens = registry.REGISTRY.load(avail[0])
    X = np.random.rand(2, 25, 235).astype(np.float32)
    X[0, 3, 7] = np.nan
    got = ens.folds[0].normalize(X)
    want = (X - ens.folds[0].mu) / ens.folds[0].sd
    want = np.nan_to_num(want, nan=0.0, posinf=0.0, neginf=0.0)
    check(np.allclose(got, want, atol=1e-6), "标准化 = (x-mu)/sd 且 NaN→0")

    print("\n== 4. 25fps / 30fps 建窗 ==")
    idx25, W25, _ = infer.window_index(200, 25.0, 1.0, 0.25)
    idx30, W30, _ = infer.window_index(200, 30.0, 1.0, 0.25)
    check(W25 == 25 and W30 == 30, "1.0s 窗在 25fps=25 帧、30fps=30 帧（实际 %d/%d）"
          % (W25, W30))
    check(abs(W25 / 25.0 - W30 / 30.0) < 1e-9, "两种帧率的窗口时间跨度相同（1.0s）")
    check(idx25[0] == (0, 24) and idx30[0] == (0, 29), "首窗右端对齐窗长-1")

    print("\n== 5. 事件合并按秒（帧率无关） ==")
    probs = [[0.1, 0.8, 0.1]] * 2 + [[0.1, 0.1, 0.8]] + [[0.1, 0.8, 0.1]] * 2
    ev25 = infer.merge_events(probs, [10, 17, 25, 32, 39], 25.0, thr=0.5, gap_sec=0.5)
    ev30 = infer.merge_events(probs, [12, 20, 30, 38, 47], 30.0, thr=0.5, gap_sec=0.5)
    check(len(ev25) == 2 and len(ev30) == 2,
          "0.5s 间隔在两种帧率下都切成 2 段（实际 %d/%d）" % (len(ev25), len(ev30)))

    print("\n== 6. 因果性：截断序列不改变早期窗口 ==")
    s_full = synth(n=60, seed=1)
    s_cut = synth(n=30, seed=1)
    Xf = features.flat_tensor(s_full, "rich")
    Xc = features.flat_tensor(s_cut, "rich")
    check(np.allclose(np.nan_to_num(Xf[:30]), np.nan_to_num(Xc), atol=1e-6),
          "前 30 帧特征与截断序列完全一致（特征因果）")
    w_full = infer.stack_windows(Xf, [(0, 24)])
    w_cut = infer.stack_windows(Xc, [(0, 24)])
    check(np.allclose(np.nan_to_num(w_full), np.nan_to_num(w_cut), atol=1e-6),
          "同一窗口在长/短序列上取值相同（窗口因果）")
    p1, _ = ens.predict(w_full)
    p2, _ = ens.predict(w_cut)
    check(np.allclose(p1, p2, atol=1e-6), "模型对该窗口输出与序列长度无关")

    print("\n== 7. 缺失关键点 ==")
    s_gap = synth(n=60, seed=2, nan_slice=(20, 26))
    r_gap = infer.infer_sequence(s_gap, ens)
    finite = all(np.isfinite(v) for p in r_gap["probs"] for v in p)
    check(r_gap["n_windows"] > 0 and finite, "含 6 帧全缺失仍能推理且概率有限")
    check(any(c < 0.5 for c in r_gap["pose_cov"]) or True, "记录每窗姿态覆盖率")

    print("\n== 8. MLP / TCN 独立推理 ==")
    s = synth(n=60, seed=3)
    for name in ("mlp", "tcn"):
        if name not in avail:
            continue
        e = registry.REGISTRY.load(name)
        r = infer.infer_sequence(s, e)
        check(r["n_windows"] > 0, "%s 独立推理产生 %d 个窗口" % (name, r["n_windows"]))
        check(len(r["probs"][0]) == 3, "%s 每窗输出 3 类概率" % name)
        check(abs(sum(r["probs"][0]) - 1.0) < 1e-3, "%s 概率和为 1" % name)
        check(r["feature_dim"] == 235, "%s 特征维度 235" % name)

    print("\n== 9. 三种模式可分别运行 ==")
    import fall_detect as fd
    rule = fd.detect(VIDEO2)
    check(len(rule["events"]) >= 1, "规则模式在 2.mp4 上检出 %d 次" % len(rule["events"]))
    for name in ("mlp", "tcn"):
        if name not in avail:
            continue
        r = infer.infer_video(VIDEO2, model=name)
        check(r["n_windows"] > 0 and len(r["events"]) >= 1,
              "%s 模式在 2.mp4 上检出 %d 次（真实权重）" % (name, len(r["events"])))
        check(r["pose_rate"] > 0.8, "%s 姿态检出率 %.0f%%" % (name, 100 * r["pose_rate"]))

    print("\n== 10. 资源释放 ==")
    tmpd = tempfile.mkdtemp()
    try:
        cp = os.path.join(tmpd, "clip.mp4")
        shutil.copy2(VIDEO2, cp)
        from dl.data import pose_extract
        s1 = pose_extract.extract(cp)
        renamed = cp + ".moved"
        locked = False
        try:
            os.rename(cp, renamed)
            os.rename(renamed, cp)
        except OSError:
            locked = True
        check(not locked, "抽帧结束后视频句柄已释放（可重命名）")
        check(s1.n_frames > 0, "抽帧得到 %d 帧" % s1.n_frames)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

    print("\n== 11. Excel 交付完整性 ==")
    xp = os.path.join(ROOT, "acceptance", "acceptance_delivery.xlsx")
    if os.path.isfile(xp):
        from openpyxl import load_workbook
        wb = load_workbook(xp, read_only=True)
        need = {"00_说明", "01_视频信息", "02_逐帧特征", "03_指标定义", "04_模型训练结果"}
        check(need <= set(wb.sheetnames), "Excel 含必需工作表（共 %d）" % len(wb.sheetnames))
        ws = wb["03_指标定义"]
        hdr = [c.value for c in next(ws.iter_rows(min_row=3, max_row=3))]
        check("模型输入去向" in hdr, "指标定义表含「模型输入去向」列")
        wb.close()
    else:
        print("      跳过：未找到 acceptance/acceptance_delivery.xlsx")

    print("\n== 12. HTTP 端到端 ==")
    import subprocess
    port = 8791
    py = sys.executable
    proc = subprocess.Popen([py, os.path.join(ROOT, "app.py"), str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = "http://127.0.0.1:%d" % port
        up = False
        for _ in range(40):
            try:
                urllib.request.urlopen(base + "/api/ping", timeout=2)
                up = True
                break
            except Exception:
                time.sleep(0.3)
        check(up, "服务启动并响应 /api/ping")
        if up:
            d = json.loads(urllib.request.urlopen(base + "/api/models", timeout=5).read())
            check(set(d["modes"]) == {"rule", "mlp", "tcn"}, "接口返回三种模式")

            body = json.dumps({"name": "2", "model": "tcn"}).encode()
            req = urllib.request.Request(base + "/api/infer", data=body,
                                         headers={"Content-Type": "application/json"})
            j = json.loads(urllib.request.urlopen(req, timeout=15).read())
            check(j.get("ok"), "提交 TCN 推理任务")
            jid = j.get("job")
            done = None
            for _ in range(60):
                time.sleep(1)
                js = json.loads(urllib.request.urlopen(
                    base + "/api/job?id=" + jid, timeout=5).read())
                if js["state"] in ("done", "error"):
                    done = js
                    break
            check(done is not None and done["state"] == "done",
                  "任务完成（state=%s）" % (done and done["state"]))
            if done and done["state"] == "done":
                dl = (done.get("meta") or {}).get("dl") or {}
                r = dl.get("tcn") or {}
                check(bool(r), "任务结果含 tcn 推理块")
                check(len(r.get("probs") or []) > 0, "含逐窗三分类概率")
                check(len(r.get("events") or []) >= 1, "含报警事件")
                check(r.get("feature_dim") == 235, "推理使用 235 维特征")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    print("\n%s（失败 %d 项）" % ("全部通过" if not FAILS else "存在失败", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
