# -*- coding: utf-8 -*-
"""数据层测试：维度、帧率、窗口因果性、掩码、折隔离、标签一致性、模型结构。

分三层，缺哪层数据就只跳过哪层：
  A. 纯逻辑 / 合成序列（不需 URFD、不需 torch）
  B. 真实 URFD 序列（需 FALL_URFD 或 data/urfd）
  C. 模型结构（需 torch）

运行:  <venv>/python.exe tests/test_dl.py [--strict]
退出码: 0 = 全部执行且通过；1 = 有失败；2 = 严格模式下有跳过（INCOMPLETE）
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make, synth_sequence        # noqa: E402

from dl import config as C                      # noqa: E402
from dl.data import features, pose_source, window  # noqa: E402

H = None
HAVE_URFD = os.path.isdir(C.KP_DIR) and os.path.isfile(C.FALL_CSV)


def check(cond, msg, detail=""):
    return H.check(cond, msg, detail)


def part_logic():
    """A. 不依赖 URFD：合成序列上的维度、建窗、因果、缺失。"""
    H.section("A1. 关键点与特征维度（合成序列）")
    s = synth_sequence(n=60)
    check(s.kp.shape[1:] == (33, 2), "关键点形状为 (T,33,2)，实际 %s" % (s.kp.shape[1:],))
    check(s.vis.shape[1] == 33, "可见度形状为 (T,33)，实际 %s" % (s.vis.shape[1],))
    arr, mask = features.node_tensor(s, "rich")
    check(arr.shape[0] == s.n_frames and arr.shape[-1] == 33,
          "节点张量形状 (T,F,33)，实际 %s" % (arr.shape,))
    flat = features.flat_tensor(s, "rich")
    check(flat.shape[1] == 33 * 7 + 4,
          "扁平常量维度 = 33*7+4 = %d，实际 %d" % (33 * 7 + 4, flat.shape[1]))
    check(np.isfinite(flat[:, -1]).all(), "平均可见度列无 NaN")

    H.section("A2. 帧率与窗口长度（合成序列）")
    for fps in (25.0, 30.0):
        ws, _ = window.build_index([synth_sequence(n=200, fps=fps)], 2.0, 0.5)
        if not ws:
            check(False, "%.0ffps 应能建出窗口" % fps)
            continue
        got = ws[0].end - ws[0].start + 1
        check(got == int(round(2.0 * fps)),
              "%.0ffps 下 2s 窗口 = %d 帧（实际 %d）" % (fps, int(round(2.0 * fps)), got))

    H.section("A3. 窗口因果性（不触碰未来帧，合成序列）")
    s60 = synth_sequence(n=60)
    w = window.build_index([s60], 2.0, 0.5)[0][0]
    W = w.end - w.start + 1
    check(w.start == w.end - W + 1, "窗口 = [end-W+1, end]，实际 start=%d end=%d" % (w.start, w.end))
    check(w.end + 1 <= s60.n_frames, "窗口末端不越过序列末尾")
    arr0, _ = features.node_tensor(s60, "rich")
    before = arr0[w.start:w.end + 1].copy()
    kp2 = s60.kp.copy()
    kp2[w.end + 1:] = np.nan                    # 破坏未来帧
    seq2 = pose_source.Sequence(
        name=s60.name, fps=s60.fps, width=s60.width, height=s60.height, kp=kp2,
        vis=s60.vis.copy(), frame_ok=s60.frame_ok.copy(), labels=s60.labels.copy(),
        seq_class=s60.seq_class, fold=s60.fold)
    arr2, _ = features.node_tensor(seq2, "rich")
    check(np.allclose(before, arr2[w.start:w.end + 1], equal_nan=True),
          "改掉未来帧后该窗口特征完全不变")

    H.section("A4. 缺失关键点处理（合成序列，指定缺失 5 帧）")
    s_gap = synth_sequence(n=60, nan_slice=(10, 15))
    arrg, maskg = features.node_tensor(s_gap, "rich")
    check(not s_gap.frame_ok[10] and s_gap.frame_ok[9],
          "frame_ok 只在缺失区间为 False（第 9 真 / 第 10 假）")
    check((~maskg[10]).all(), "无姿态帧 t=10 的掩码全为 False")
    check(np.isnan(arrg[10]).all(), "无姿态帧的特征全为 NaN（不伪造坐标）")
    check(np.isfinite(arrg[9]).any(), "有姿态帧的特征为有限值（未误伤相邻帧）")


def part_urfd():
    """B. 真实 URFD：序列维度、帧率、折隔离、标签统计。"""
    seqs = pose_source.load_all()
    by_name = {s.name: s for s in seqs}        # noqa: F841

    H.section("B1. 真实序列维度")
    s = seqs[0]
    check(s.kp.shape[1:] == (33, 2), "关键点形状为 (T,33,2)，实际 %s" % (s.kp.shape[1:],))
    check(s.vis.shape[1] == 33, "可见度形状为 (T,33)，实际 %s" % (s.vis.shape[1],))
    check(len(seqs) == 70, "URFD 载入 70 段序列，实际 %d" % len(seqs))
    check(all(abs(x.fps - 30.0) < 1e-6 for x in seqs), "URFD 全部序列为 30fps")

    H.section("B2. 折隔离（窗口不跨序列）")
    windows, _ = window.build_index(seqs, 2.0, 0.5)
    fold_of = {x.name: x.fold for x in seqs}
    bad = [x for x in windows if x.fold != fold_of[x.seq]]
    check(not bad, "%d 个窗口的折号与所属序列一致" % len(windows))
    per_fold = {}
    for x in windows:
        per_fold.setdefault(x.fold, set()).add(x.seq)
    cross = [f for f, ss in per_fold.items() if len({fold_of[n] for n in ss}) > 1]
    check(not cross, "每个折内序列归属唯一")

    H.section("B3. 标签一致性与模糊段排除")
    labs = pose_source.sequence_label_table(seqs)
    total = sum(len(v) for v in labs)
    counts = {n: 0 for n in C.CLASS_NAMES}
    for v in labs:
        for k in C.CLASS_NAMES:
            counts[k] += int((v == C.CLASS_TO_ID[k]).sum())
    check(total == 11936, "逐帧标签表覆盖 11936 帧，实际 %d" % total)
    check(counts["normal"] == 7452, "normal = 7452，实际 %d" % counts["normal"])
    check(counts["fall"] == 1803, "fall = 1803（fall 序列的 0+1），实际 %d" % counts["fall"])
    check(counts["intentional_lying"] == 1470,
          "intentional_lying = 1470（adl 的 1），实际 %d" % counts["intentional_lying"])

    adl31 = [x for x in seqs if x.name == "adl-31-cam0"][0]
    lab31 = pose_source.sequence_label_table([adl31])[0]
    raw0 = int((adl31.labels == C.LABEL_TRANSITION).sum())
    used0 = int((lab31 == C.CLASS_TO_ID["intentional_lying"]).sum())
    check(raw0 > 0 and used0 == int((adl31.labels == C.LABEL_LYING).sum()),
          "adl-31 的 0 段（含起身）未并入主动躺下：0 段 %d 帧，入训躺下帧 %d" % (raw0, used0))


def part_models():
    """C. 模型结构（需 torch）。"""
    import torch
    from dl.models import TCN, MLP, STGCN
    from dl.models.stgcn import adjacency_info

    H.section("C1. 骨架图拓扑")
    info = adjacency_info()
    check(info["nodes"] == 33, "节点数 33，实际 %d" % info["nodes"])
    check(info["isolated"] == 0, "无孤立节点（最小度 %d）" % info["min_deg"])
    check(info["directed_edges_x2"] == 70, "无向边 35 条（双向 70），实际 %d" % info["directed_edges_x2"])

    H.section("C2. 严格因果性（延长序列后早期输出不变）")
    torch.manual_seed(0)
    L, EXT = 60, 100

    tcn = TCN(235).eval()
    x = torch.randn(2, L, 235)
    y = tcn.forward_sequence(x)
    x2 = torch.cat([x, torch.randn(2, EXT - L, 235)], dim=1)
    y2 = tcn.forward_sequence(x2)
    check(float((y2[:, :L] - y).abs().max()) < 1e-5,
          "TCN：延长到 %d 帧后前 %d 帧 logits 不变（最大差 %.2e）"
          % (EXT, L, float((y2[:, :L] - y).abs().max())))

    sg = STGCN(7).eval()
    xn = torch.randn(2, 7, L, 33)
    mn = torch.ones(2, L, 33)
    yn = sg.forward_sequence(xn, mn)
    xn2 = torch.cat([xn, torch.randn(2, 7, EXT - L, 33)], dim=2)
    mn2 = torch.cat([mn, torch.ones(2, EXT - L, 33)], dim=1)
    yn2 = sg.forward_sequence(xn2, mn2)
    check(float((yn2[:, :L] - yn).abs().max()) < 1e-5,
          "ST-GCN：同上，最大差 %.2e" % float((yn2[:, :L] - yn).abs().max()))

    H.section("C3. CPU 推理与参数量")
    mlp = MLP(235).eval()
    n_mlp = sum(p.numel() for p in mlp.parameters())
    n_tcn = sum(p.numel() for p in tcn.parameters())
    n_sg = sum(p.numel() for p in sg.parameters())
    check(n_mlp == 60675, "MLP 参数量 60,675（实际 %d，README / metrics.json 需一致）" % n_mlp)
    check(n_tcn < 500_000, "TCN 参数量 %d < 0.5M" % n_tcn)
    check(n_sg < 500_000, "ST-GCN 参数量 %d < 0.5M" % n_sg)
    with torch.no_grad():
        check(tuple(mlp(torch.randn(2, 25, 235)).shape) == (2, 3), "MLP 前向输出 (2,3)")
    with torch.no_grad():
        o1 = tcn(x)
        o2 = sg(xn, mn)
    check(tuple(o1.shape) == (2, 3) and tuple(o2.shape) == (2, 3),
          "CPU 前向输出 (2,3)：TCN %s / ST-GCN %s" % (tuple(o1.shape), tuple(o2.shape)))

    H.section("C4. 保存/加载一致性")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp = f.name
    torch.save({"state": tcn.state_dict(), "in_dim": 235}, tmp)
    tcn2 = TCN(235)
    tcn2.load_state_dict(torch.load(tmp, map_location="cpu")["state"])
    tcn2.eval()
    with torch.no_grad():
        check(float((tcn2(x) - tcn(x)).abs().max()) < 1e-6, "重新加载后输出一致")
    os.unlink(tmp)

    H.section("C5. 掩码全 False 时不出 NaN")
    m0 = torch.zeros(2, L, 33)
    with torch.no_grad():
        o = sg(xn, m0)
    check(bool(torch.isfinite(o).all()), "全掩码输入仍输出有限值（不产生 NaN）")

    H.add_meta("params", {"mlp": n_mlp, "tcn": n_tcn, "stgcn": n_sg})


def main():
    global H
    sys.stdout.reconfigure(encoding="utf-8")
    H = make("dl", "数据层与模型")

    part_logic()

    if HAVE_URFD:
        part_urfd()
    else:
        H.section("B. 真实 URFD 数据（需数据集）")
        H.note("期望关键点：%s" % C.KP_DIR)
        H.note("期望标注：%s" % C.FALL_CSV)
        H.note("解决：设 FALL_URFD=<URFD 根目录>，或把数据放到 data/urfd/")
        for sec in ("B1. 真实序列维度", "B2. 折隔离（窗口不跨序列）",
                    "B3. 标签一致性与模糊段排除"):
            H.skip(sec, "缺少 URFD 数据集（%s）" % ("关键点/标注不全" if os.path.isdir(C.KP_DIR) else "关键点目录不存在"))

    try:
        part_models()
    except ImportError as e:
        H.section("C. 模型结构（需 torch）")
        for sec in ("C1. 骨架图拓扑", "C2. 严格因果性", "C3. CPU 推理与参数量",
                    "C4. 保存/加载一致性", "C5. 掩码全 False"):
            H.skip(sec, "未安装 torch（%s）" % e)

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
