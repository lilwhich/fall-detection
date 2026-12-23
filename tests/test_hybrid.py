# -*- coding: utf-8 -*-
"""混合融合与 B 路姿态否决：纯逻辑单测（不依赖 URFD / 权重 / 视频）。

覆盖 4723099 新增的三块逻辑：
  1. fall_detect.pose_scale_for（低分辨率放大 / 高分辨率原生 1.0x / 长边封顶 1280）
  2. fall_detect.filter_b_with_pose（B 路候选被 A 路直立姿态否决）
  3. dl.fusion.fuse_rule_and_dl（规则事件 + MLP/TCN 加权复核 + 两种兜底）
  4. dl.train.augment_training_windows（仅在训练折内使用的骨架增强）

运行:  <venv>/python.exe tests/test_hybrid.py [--strict]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make                          # noqa: E402
import fall_detect as fd                          # noqa: E402
from dl import fusion                             # noqa: E402
from dl import train as dl_train                  # noqa: E402

H = None


def check(cond, msg, detail=""):
    return H.check(cond, msg, detail)


def _mk_feats(n=10, aspect=0.35, angle=10.0, hip_y=0.60, ok=True):
    return [{"ok": ok, "aspect": aspect, "angle": angle, "hip_y": hip_y} for _ in range(n)]


def _mk_rows(n=10, cy=0.50, ok=True):
    return [{"ok": ok, "cy": cy} for _ in range(n)]


def _ev(t0=0, t1=9, route="B"):
    return {"t_start": float(t0), "t_start_idx": t0, "t_confirmed_idx": t1, "route": route}


def _dl(times, pf_mlp, pf_tcn=None, pose_rate=1.0):
    def one(pfs):
        return {"times": list(times), "probs": [[0.0, float(p), 0.0] for p in pfs],
                "pose_cov": [1.0] * len(times), "pose_rate": pose_rate}
    out = {"mlp": one(pf_mlp)}
    if pf_tcn is not None:
        out["tcn"] = one(pf_tcn)
    return out


def part_cfg():
    H.section("1. 参数常量（改动即变更判定口径）")
    check(fd.CFG["b_pose_veto"] is True, "CFG[b_pose_veto] 默认开启")
    check(fd.CFG["b_veto_cov"] == 0.80, "CFG[b_veto_cov] == 0.80（实际 %r）" % fd.CFG["b_veto_cov"])
    check(fd.CFG["b_veto_asp"] == 0.60, "CFG[b_veto_asp] == 0.60（实际 %r）" % fd.CFG["b_veto_asp"])
    check(fd.CFG["b_veto_ang"] == 25.0, "CFG[b_veto_ang] == 25.0（实际 %r）" % fd.CFG["b_veto_ang"])
    check(fusion.W_MLP_DEFAULT == 0.6, "融合 w_mlp 默认 0.6（实际 %r）" % fusion.W_MLP_DEFAULT)
    check(fusion.P_THR_DEFAULT == 0.50, "融合 p_thr 默认 0.50（实际 %r）" % fusion.P_THR_DEFAULT)
    check(fusion.MARGIN_DEFAULT == 1.0, "融合 margin 默认 1.0s（实际 %r）" % fusion.MARGIN_DEFAULT)
    check(fusion.MIN_POSE_RATE_DEFAULT == 0.65,
          "融合 min_pose_rate 默认 0.65（实际 %r）" % fusion.MIN_POSE_RATE_DEFAULT)


def part_scale():
    H.section("2. pose_scale_for：仅低分辨率小画面放大")
    check(fd.pose_scale_for(320, 240) == 2.0, "320x240（URFD）放大 2.0 倍")
    check(fd.pose_scale_for(240, 180) == 2.0, "240x180 放大 2.0 倍")
    check(fd.pose_scale_for(479, 300) == 2.0, "长边 479 < 480 仍放大 2.0 倍")
    check(fd.pose_scale_for(640, 480) == 1.0, "640x480（1.mp4）原生 1.0 倍")
    check(fd.pose_scale_for(480, 360) == 1.0, "长边 480 边界原生 1.0 倍")
    check(fd.pose_scale_for(1920, 1080) == 1.0, "1920x1080 原生 1.0 倍")
    check(fd.pose_scale_for(700, 400) == 1.0, "700x400 长边 >= 480 原生 1.0 倍")
    s = fd.pose_scale_for(300, 479)
    check(s == 2.0 and max(300, 479) * s <= 1280, "长边 479 放大后不超过 1280（实际 %.4f）" % s)


def part_veto():
    H.section("3. filter_b_with_pose：B 路候选被 A 路直立姿态否决")
    feats = _mk_feats()
    kept, vetoed = fd.filter_b_with_pose([_ev()], feats, _mk_rows())
    check(len(kept) == 0 and len(vetoed) == 1, "直立高覆盖 + 质心在髋部上方 -> 否决")

    kept, vetoed = fd.filter_b_with_pose([_ev()], feats, _mk_rows(cy=0.70))
    check(len(kept) == 1 and len(vetoed) == 0, "前景质心低于髋部（cy > hip_y）-> 保留")

    half = _mk_feats()
    for i in range(0, 10, 2):
        half[i]["ok"] = False
    kept, vetoed = fd.filter_b_with_pose([_ev()], half, _mk_rows())
    check(len(kept) == 1 and len(vetoed) == 0, "姿态覆盖 0.5 < 0.80 -> 保留")

    kept, vetoed = fd.filter_b_with_pose([_ev()], _mk_feats(aspect=0.70), _mk_rows())
    check(len(kept) == 1 and len(vetoed) == 0, "宽高比 0.70 >= 0.60 -> 保留")

    kept, vetoed = fd.filter_b_with_pose([_ev()], _mk_feats(angle=30.0), _mk_rows())
    check(len(kept) == 1 and len(vetoed) == 0, "躯干倾角 30 >= 25 -> 保留")

    kept, vetoed = fd.filter_b_with_pose([_ev()], _mk_feats(aspect=0.59, angle=24.9), _mk_rows(cy=0.59))
    check(len(kept) == 0 and len(vetoed) == 1, "边界内（asp 0.59 / ang 24.9 / cy<=hip）-> 否决")

    kept, vetoed = fd.filter_b_with_pose([_ev()], feats, rows=None)
    check(len(kept) == 0 and len(vetoed) == 1, "未提供 rows 时仅按姿态判定 -> 否决")

    kept, vetoed = fd.filter_b_with_pose([], feats, _mk_rows())
    check(kept == [] and vetoed == [], "空候选列表 -> 空输出")

    fd.CFG["b_pose_veto"] = False
    try:
        kept, vetoed = fd.filter_b_with_pose([_ev()], feats, _mk_rows())
        check(len(kept) == 1 and len(vetoed) == 0, "b_pose_veto=False 时全部保留")
    finally:
        fd.CFG["b_pose_veto"] = True

    # 同一段里两段事件：只有直立段被否决
    feats2 = _mk_feats(n=10, aspect=0.35, angle=10.0, hip_y=0.60) + \
             _mk_feats(n=10, aspect=1.40, angle=70.0, hip_y=0.80)
    ev_upright = _ev(0, 9)
    ev_lying = _ev(10, 19)
    kept, vetoed = fd.filter_b_with_pose([ev_upright, ev_lying], feats2, _mk_rows(n=20, cy=0.50))
    check(len(kept) == 1 and kept[0] is ev_lying and vetoed == [ev_upright],
          "只否决直立段，横向段保留")


def part_fusion():
    H.section("4. fuse_rule_and_dl：加权复核与兜底")
    ev = [{"t_start": 1.0, "routes": "B"}]
    dl = _dl([1.0], [0.9], [0.5])          # 0.6*0.9 + 0.4*0.5 = 0.74
    out = fusion.fuse_rule_and_dl(ev, dl)
    e = out["events"][0] if out["events"] else {}
    check(len(out["events"]) == 1 and out["rejected"] == [], "0.74 >= 0.50 -> 保留")
    check(e.get("fusion_reason") == "dl_confirmed", "fusion_reason == dl_confirmed")
    check(abs(e.get("fusion_prob", -1) - 0.74) < 1e-6, "加权概率 = 0.6*MLP + 0.4*TCN = 0.74")
    check(e.get("fusion_source") == "mlp+tcn", "fusion_source == mlp+tcn")
    check(e.get("rule_route") == "B" and e.get("t") == 1.0, "保留原事件字段 t / rule_route")

    dl = _dl([1.0], [0.5], [0.5])
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(len(out["events"]) == 1, "概率恰好等于阈值 0.50 -> 确认（>=）")

    dl = _dl([1.0], [0.4], [0.4])
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(len(out["events"]) == 0 and len(out["rejected"]) == 1, "0.40 < 0.50 -> 否决")
    check(out["rejected"][0].get("fusion_reason") == "dl_vetoed", "rejected 标记 dl_vetoed")
    check(out["fall_count"] == 0, "fall_count == len(events)")

    dl = _dl([5.0], [0.99], [0.99])
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(len(out["events"]) == 1 and out["events"][0].get("fusion_reason") == "fallback_no_dl",
          "±1.0s 内无 DL 窗口 -> fallback_no_dl（保留）")
    check(out["events"][0].get("fusion_prob") is None, "fallback_no_dl 时 fusion_prob 为 None")

    dl = _dl([2.0], [0.99], [0.99])
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(out["events"] and out["events"][0].get("fusion_reason") == "dl_confirmed",
          "边界 |2.0-1.0| == margin 1.0 -> 纳入复核")
    dl = _dl([2.01], [0.99], [0.99])
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(out["events"] and out["events"][0].get("fusion_reason") == "fallback_no_dl",
          "边界外 |2.01-1.0| > margin -> 不纳入")

    dl = _dl([1.0], [0.99], [0.99], pose_rate=0.64)
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(len(out["events"]) == 1 and out["events"][0].get("fusion_reason") == "fallback_low_pose",
          "整段姿态率 0.64 < 0.65 -> fallback_low_pose（保留）")
    dl = _dl([1.0], [0.99], [0.99], pose_rate=0.65)
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(out["events"] and out["events"][0].get("fusion_reason") == "dl_confirmed",
          "整段姿态率 0.65 == 阈值 -> 正常复核")

    evs = [{"t": 1.0, "gate": "未参与", "rule": "morphology"},
           {"t": 1.0, "gate": "通过", "route": "B"}]
    dl = _dl([1.0], [0.99], [0.99])
    out = fusion.fuse_rule_and_dl(evs, dl)
    check(out["n_candidates"] == 1 and len(out["events"]) == 1,
          "demo JSON 形态：仅处理 gate == 通过 的事件")

    dl = _dl([1.0], [0.99], [0.8])
    out = fusion.fuse_rule_and_dl(ev, dl, w_mlp=0.0)
    check(out["events"] and abs(out["events"][0].get("fusion_prob", -1) - 0.8) < 1e-6,
          "w_mlp=0.0 时等价纯 TCN 概率（0.80）")

    dl = {"tcn": {"times": [1.0], "probs": [[0.0, 0.8, 0.0]], "pose_cov": [1.0], "pose_rate": 1.0}}
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(out["events"] and out["events"][0].get("fusion_source") == "tcn",
          "仅有 TCN 时 fusion_source == tcn")

    dl = {"mlp": {"times": [1.0], "probs": [[0.0, 0.9, 0.0]], "pose_cov": [1.0], "pose_rate": 1.0},
          "tcn": {"times": [1.0, 1.5], "probs": [[0.0, 0.1, 0.0], [0.0, 0.1, 0.0]],
                  "pose_cov": [1.0, 1.0], "pose_rate": 1.0}}
    out = fusion.fuse_rule_and_dl(ev, dl)
    check(out["events"] and abs(out["events"][0].get("fusion_prob", -1) - 0.58) < 1e-6,
          "两路时间点取交集后加权（0.6*0.9 + 0.4*0.1 = 0.58）")


def part_aug():
    H.section("5. augment_training_windows：训练折内骨架增强")
    rng = np.random.default_rng(0)
    X = rng.normal(0.5, 0.1, size=(4, 6, 235)).astype(np.float32)
    y = np.array([0, 1, 2, 1], dtype=np.int64)
    Xa, ya = dl_train.augment_training_windows(X, y, mode="rich", seed=42)
    check(Xa.shape == (12, 6, 235), "增强后样本数 ×3，形状 (12,6,235)（实际 %s）" % (Xa.shape,))
    check(ya.shape == (12,) and np.array_equal(ya[:4], y), "标签同步 ×3，前 4 个为原始标签")
    check(np.allclose(Xa[:4], X), "第 1 份 = 原始窗口")
    # 第 2 份 = 解剖左右镜像：11(L_SHO) <-> 12(R_SHO)
    # flat_tensor 布局为「点优先」：index = point * 7 + channel（x,y,vis,vx,vy,nx,ny）
    flip = Xa[4:8]
    check(np.allclose(flip[:, :, 11 * 7 + 0], 1.0 - X[:, :, 12 * 7 + 0]),
          "镜像：x@L_SHO = 1 - x@R_SHO")
    check(np.allclose(flip[:, :, 11 * 7 + 1], X[:, :, 12 * 7 + 1]), "镜像：y 通道只交换点序")
    check(np.allclose(flip[:, :, 11 * 7 + 3], -X[:, :, 12 * 7 + 3]),
          "镜像：vx@L_SHO = -vx@R_SHO")
    check(np.allclose(flip[:, :, 11 * 7 + 5], -X[:, :, 12 * 7 + 5]),
          "镜像：nx@L_SHO = -nx@R_SHO")
    check(np.allclose(flip[:, :, 11 * 7 + 6], X[:, :, 12 * 7 + 6]), "镜像：ny 通道只交换点序")
    check(np.allclose(flip[:, :, 0], 1.0 - X[:, :, 0]) and np.allclose(flip[:, :, 1], X[:, :, 1]),
          "镜像：鼻尖（0 号点）只翻 x -> 1-x，y 不变")
    check(np.allclose(flip[:, :, 231:], X[:, :, 231:]), "镜像：4 个全局量不变")
    Xb, yb = dl_train.augment_training_windows(X, y, mode="basic", seed=42)
    check(Xb.shape == X.shape and np.array_equal(yb, y), "mode != rich 时原样返回")
    Xs, ys = dl_train.augment_training_windows(X[:1], y[:1], mode="rich", seed=7)
    check(Xs.shape[0] == 3 and np.allclose(Xs[0], X[0]), "单样本也可增强（3 份）")


def main():
    global H
    sys.stdout.reconfigure(encoding="utf-8")
    H = make("hybrid", "混合融合与姿态否决")
    part_cfg()
    part_scale()
    part_veto()
    part_fusion()
    part_aug()
    H.add_meta("fusion", {"w_mlp": fusion.W_MLP_DEFAULT, "p_thr": fusion.P_THR_DEFAULT,
                          "margin_sec": fusion.MARGIN_DEFAULT,
                          "min_pose_rate": fusion.MIN_POSE_RATE_DEFAULT})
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
