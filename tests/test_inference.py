# -*- coding: utf-8 -*-
"""推理链路测试：注册表、建窗、事件合并、权重加载、维度、归一化、因果、缺失点、
两种模型、三种模式、资源释放、Excel、HTTP 端到端。

与 tests/test_regression.py（规则）、test_dl.py（数据层）、test_acceptance.py（验收数据）、
test_frontend.py（前端契约）并列，互不替代。

运行:  <venv>/python.exe tests/test_inference.py [--strict]
退出码: 0 = 全部执行且通过；1 = 有失败；2 = 严格模式下有跳过（INCOMPLETE）

两条原则（2026-12-12 审计后）：
1. 没有权重就明确 SKIP，不伪装成 PASS —— 但**不依赖权重**的用例（建窗、事件合并、
   资源释放、Excel、服务启动）仍照常执行，能测多少测多少。
2. 断言必须真的可能为假。历史上这里有过 `check(... or True)` 这种恒真写法，
   等于什么都没验，已替换为对 pose_cov 长度/范围/下降量的具体断言。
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
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make                         # noqa: E402

from dl import config as C                      # noqa: E402
from dl import infer, registry                  # noqa: E402
from dl.data import features, pose_source       # noqa: E402

H = None
VIDEO2 = os.path.join(ROOT, "videos", "2.mp4")


def check(cond, msg, detail=""):
    return H.check(cond, msg, detail)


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
    global H
    sys.stdout.reconfigure(encoding="utf-8")
    H = make("inference", "深度推理")

    # ---------------------------------------------------------------- 1
    H.section("1. 模型注册表（无需权重）")
    st = registry.REGISTRY.status()
    check(set(st.keys()) >= {"mlp", "tcn"}, "注册表包含 mlp / tcn（实际 %s）" % sorted(st))
    for n in ("mlp", "tcn"):
        if n in st:
            check(st[n]["expected_dim"] == 235,
                  "%s 期望输入维度 235（实际 %s）" % (n, st[n]["expected_dim"]))
            check(st[n]["state"] in ("ok", "missing", "incompatible", "error"),
                  "%s 状态取值合法（%s）" % (n, st[n]["state"]))

    avail = [n for n, i in st.items() if i["available"]]
    H.add_meta("weights", {n: {"state": st[n]["state"], "set": st[n]["weights_set"],
                               "reason": st[n]["reason"]} for n in st})
    H.add_meta("models_available", avail)
    for n in avail:
        check(len(st[n]["folds"]) == 5, "%s 注册表报告 5 折（实际 %d）" % (n, len(st[n]["folds"])))

    if avail:
        H.note("可用模型: %s（权重集 %s）"
               % (avail, ", ".join("%s=%s" % (n, st[n]["weights_set_label"]) for n in avail)))
    else:
        H.note("没有可用权重：权重相关用例将标 SKIP；建窗/合并/资源/Excel/服务仍会执行")

    # ---------------------------------------------------------------- 2
    H.section("2. 25fps / 30fps 建窗（无需权重）")
    idx25, W25, _ = infer.window_index(200, 25.0, 1.0, 0.25)
    idx30, W30, _ = infer.window_index(200, 30.0, 1.0, 0.25)
    check(W25 == 25 and W30 == 30,
          "1.0s 窗在 25fps=25 帧、30fps=30 帧（实际 %d/%d）" % (W25, W30))
    check(abs(W25 / 25.0 - W30 / 30.0) < 1e-9, "两种帧率的窗口时间跨度相同（1.0s）")
    check(idx25[0] == (0, 24) and idx30[0] == (0, 29), "首窗右端对齐窗长-1")
    short, _, _ = infer.window_index(10, 25.0, 1.0, 0.25)
    check(short == [], "短于一个窗口的视频不产生窗口（避免越界切片）")

    # ---------------------------------------------------------------- 3
    H.section("3. 事件合并按秒（无需权重）")
    probs = [[0.1, 0.8, 0.1]] * 2 + [[0.1, 0.1, 0.8]] + [[0.1, 0.8, 0.1]] * 2
    ev25 = infer.merge_events(probs, [10, 17, 25, 32, 39], 25.0, thr=0.5, gap_sec=0.5)
    ev30 = infer.merge_events(probs, [12, 20, 30, 38, 47], 30.0, thr=0.5, gap_sec=0.5)
    check(len(ev25) == 2 and len(ev30) == 2,
          "0.5s 间隔在两种帧率下都切成 2 段（实际 %d/%d）" % (len(ev25), len(ev30)))
    only_low = [[0.1, 0.45, 0.45]]
    check(infer.merge_events(only_low, [24], 25.0, thr=0.5) == [],
          "p_fall=0.45 < 阈值 0.5 不报事件（阈值真的生效）")

    # ---------------------------------------------------------------- 权重相关
    if not avail:
        reason = "缺少可用权重（%s）" % "/".join(sorted(st))
        H.note("原因：" + "；".join("%s=%s" % (n, st[n]["reason"]) for n in sorted(st) if st[n]["reason"]))
        H.note("解决：从 Release models-v1 下载 fall-detection-models-nested-v1.zip，"
               "解压到 acceptance/models_nested/（详见 README「模型权重」一节）")
        for sec in ("4. 权重加载与维度", "5. 归一化与训练一致", "6. 因果性（截断序列）",
                    "7. 缺失关键点", "8. MLP / TCN 独立推理", "9. 三种模式（深度部分）"):
            H.section(sec + "（需权重）")
            H.skip(sec, reason)
        ens = None
    else:
        H.section("4. 权重加载与维度（需权重）")
        for name in avail:
            ens_ = registry.REGISTRY.load(name)
            check(len(ens_.folds) == 5, "%s 加载 5 折（实际 %d）" % (name, len(ens_.folds)))
            check(all(f.train_in_dim == 235 for f in ens_.folds), "%s 每折 in_dim 均为 235" % name)
            ok_norm = all(len(f.mu) == 235 and len(f.sd) == 235 for f in ens_.folds)
            check(ok_norm, "%s 每折 mu/sd 长度均为 235" % name)

        H.section("5. 归一化与训练一致（需权重）")
        ens = registry.REGISTRY.load(avail[0])
        X = np.random.rand(2, 25, 235).astype(np.float32)
        X[0, 3, 7] = np.nan
        got = ens.folds[0].normalize(X)
        want = (X - ens.folds[0].mu) / ens.folds[0].sd
        want = np.nan_to_num(want, nan=0.0, posinf=0.0, neginf=0.0)
        check(np.allclose(got, want, atol=1e-6), "标准化 = (x-mu)/sd 且 NaN→0")

        H.section("6. 因果性：截断序列不改变早期窗口（需权重）")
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

        H.section("7. 缺失关键点（需权重）")
        s_gap = synth(n=60, seed=2, nan_slice=(20, 26))
        r_gap = infer.infer_sequence(s_gap, ens)
        finite = all(np.isfinite(v) for p in r_gap["probs"] for v in p)
        check(r_gap["n_windows"] > 0 and finite, "含 6 帧全缺失仍能推理且概率有限")

        cov = r_gap["pose_cov"]
        check(len(cov) == r_gap["n_windows"],
              "每窗都有姿态覆盖率（%d 窗口 / %d 值）" % (r_gap["n_windows"], len(cov)))
        check(all(np.isfinite(c) and 0.0 <= c <= 1.0 for c in cov),
              "覆盖率均为 [0,1] 内的有限值（min=%.3f max=%.3f）" % (min(cov), max(cov)))
        # 缺失帧是 20~25，窗口 (0,24)/(6,30)/(12,36)/(18,42) 都会覆盖到，覆盖率必须下降
        dropped = [i for i, c in enumerate(cov) if c < 1.0]
        check(len(dropped) >= 3,
              "覆盖缺失帧的窗口覆盖率确实下降（%d 个窗口 <1.0）" % len(dropped))
        check(min(cov) < 0.9, "最低覆盖率 <0.9（实际 %.3f，6/25 帧缺失）" % min(cov))
        check(r_gap["pose_rate"] < 1.0,
              "整段姿态率反映缺失（%.3f，缺失 6/60 帧）" % r_gap["pose_rate"])

        # 缺失更多、让覆盖率跌破 50% 时，接口必须给出 warn，而不是静默给低质量结论
        s_bad = synth(n=60, seed=2, nan_slice=(0, 40))
        r_bad = infer.infer_sequence(s_bad, ens)
        check("warn" in r_bad, "覆盖率 <50%% 的窗口触发 warn（warn=%r）"
              % (r_bad.get("warn") or ""))
        check(min(r_bad["pose_cov"]) < 0.5, "覆盖率最低 %.3f < 0.5" % min(r_bad["pose_cov"]))

        H.section("8. MLP / TCN 独立推理（需权重）")
        s = synth(n=60, seed=3)
        for name in ("mlp", "tcn"):
            if name not in avail:
                H.skip("%s 独立推理" % name.upper(), "该模型权重不可用")
                continue
            e = registry.REGISTRY.load(name)
            r = infer.infer_sequence(s, e)
            check(r["n_windows"] > 0, "%s 独立推理产生 %d 个窗口" % (name, r["n_windows"]))
            check(len(r["probs"][0]) == 3, "%s 每窗输出 3 类概率" % name)
            check(abs(sum(r["probs"][0]) - 1.0) < 1e-3, "%s 概率和为 1" % name)
            check(r["feature_dim"] == 235, "%s 特征维度 235" % name)

    # ---------------------------------------------------------------- 9
    H.section("9. 三种模式可分别运行")
    video_ok = os.path.isfile(VIDEO2)
    if not video_ok:
        H.skip("9. 三种模式可分别运行", "缺少 videos/2.mp4")
    else:
        import fall_detect as fd
        rule = fd.detect(VIDEO2)
        check(len(rule["events"]) >= 1, "规则模式在 2.mp4 上检出 %d 次" % len(rule["events"]))
        for name in ("mlp", "tcn"):
            if name not in avail:
                H.skip("%s 模式真实推理" % name.upper(), "该模型权重不可用")
                continue
            r = infer.infer_video(VIDEO2, model=name)
            check(r["n_windows"] > 0 and len(r["events"]) >= 1,
                  "%s 模式在 2.mp4 上检出 %d 次（真实权重）" % (name, len(r["events"])))
            check(r["pose_rate"] > 0.8, "%s 姿态检出率 %.0f%%" % (name, 100 * r["pose_rate"]))
            check(r.get("trusted") is True, "%s 高覆盖率时 trusted=true" % name.upper())

        # 低覆盖率必须被标记为不可信，且给出原因（不允许把 softmax 当结论）
        v1 = os.path.join(os.path.dirname(VIDEO2), "1.mp4")
        if not os.path.isfile(v1):
            H.skip("低覆盖率可信度门", "缺少 videos/1.mp4")
        elif "mlp" not in avail:
            H.skip("低覆盖率可信度门", "MLP 权重不可用")
        else:
            r1 = infer.infer_video(v1, model="mlp")
            check(r1["pose_rate"] < 0.5, "1.mp4 姿态检出率 %.1f%% < 50%%" % (100 * r1["pose_rate"]))
            check(r1.get("trusted") is False, "低覆盖率时 trusted=false（概率不作结论）")
            check(bool(r1.get("trust_reason")), "给出不可信原因：%s"
                  % (r1.get("trust_reason") or "（空）")[:40])

    # ---------------------------------------------------------------- 10
    H.section("10. 资源释放（需视频）")
    if not video_ok:
        H.skip("10. 资源释放", "缺少 videos/2.mp4")
    else:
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

    # ---------------------------------------------------------------- 11
    H.section("11. Excel 交付完整性")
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
        H.skip("11. Excel 交付完整性", "缺少 acceptance/acceptance_delivery.xlsx")

    # ---------------------------------------------------------------- 12
    H.section("12. HTTP 端到端")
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
            # 权重缺失时 /api/models 必须如实报 missing，不能报 ok
            for m in ("mlp", "tcn"):
                exp = "ok" if m in avail else st[m]["state"]
                got = (d.get("models") or {}).get(m, {}).get("state")
                check(got == exp, "/api/models 如实报告 %s 状态（%s）" % (m.upper(), got))

            # 静态文件白名单安全检查（P1-7）：拒绝隐藏文件与 .py 源码
            for bad_path in ("/.python_path", "/app.py"):
                code = None
                try:
                    urllib.request.urlopen(base + bad_path, timeout=5)
                    code = 200
                except urllib.error.HTTPError as e:
                    code = e.code
                check(code in (403, 404), "静态白名单拦截 %s（HTTP %s）" % (bad_path, code))

            # 非法 Content-Length 返回 400（P1-10）
            import http.client
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/api/scan", body=b"", headers={"Content-Length": "abc"})
            resp_cl = conn.getresponse()
            resp_cl.read()
            conn.close()
            check(resp_cl.status == 400, "非法 Content-Length 返回 400（实际 %s）" % resp_cl.status)

            if not avail:
                H.skip("12. HTTP 推理闭环", "缺少可用权重，无法提交真实推理任务")
            else:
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
                check("trace" not in (done or {}), "/api/job 不返回完整 traceback")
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

    return H.finish()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                     # 脚本自身异常不能被吞成成功
        if H is not None:
            H.crash(exc)
            sys.exit(H.finish())
        raise
