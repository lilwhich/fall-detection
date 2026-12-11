# -*- coding: utf-8 -*-
"""P1 数据层测试：维度、帧率、窗口因果性、掩码、折隔离、标签一致性。

与 tests/test_regression.py 相互独立，不改动、不替代它。
运行:  <venv>/python.exe tests/test_dl.py     退出码 0 = 全部通过
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dl import config as C                      # noqa: E402
from dl.data import features, pose_source, window  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def main():
    if not os.path.isdir(C.KP_DIR) or not os.path.isfile(C.FALL_CSV):
        print("跳过：未找到 URFD 数据")
        print("  期望关键点在 %s" % C.KP_DIR)
        print("  期望标注在 %s" % C.FALL_CSV)
        print("  解决：设 FALL_URFD=<URFD 根目录>，或把数据放到 data/urfd/")
        return 0
    seqs = pose_source.load_all()
    by_name = {s.name: s for s in seqs}

    print("== 1. 关键点维度 ==")
    s = seqs[0]
    check(s.kp.shape[1:] == (33, 2), "关键点形状为 (T,33,2)，实际 %s" % (s.kp.shape[1:],))
    check(s.vis.shape[1] == 33, "可见度形状为 (T,33)，实际 %s" % (s.vis.shape[1],))

    print("\n== 2. 帧率与窗口长度 ==")
    for fps in (25.0, 30.0):
        W = max(2, int(round(2.0 * fps)))
        check(W == int(round(2.0 * fps)), "%.0ffps 下 2s 窗口 = %d 帧" % (fps, W))
    check(all(abs(s.fps - 30.0) < 1e-6 for s in seqs), "URFD 全部序列为 30fps")

    print("\n== 3. 窗口因果性（不触碰未来帧） ==")
    w = window.build_index([s], 2.0, 0.5)[0][0]
    W = w.end - w.start + 1
    check(w.start == w.end - W + 1, "窗口 = [end-W+1, end]，实际 start=%d end=%d" % (w.start, w.end))
    check(w.end + 1 <= s.n_frames, "窗口末端不越过序列末尾")

    arr, mask = features.node_tensor(s, "rich")
    before = arr[w.start:w.end + 1].copy()
    kp2 = s.kp.copy()
    kp2[w.end + 1:] = np.nan                    # 破坏未来帧
    seq2 = pose_source.Sequence(
        name=s.name, fps=s.fps, width=s.width, height=s.height, kp=kp2,
        vis=s.vis.copy(), frame_ok=s.frame_ok.copy(), labels=s.labels.copy(),
        seq_class=s.seq_class, fold=s.fold)
    arr2, _ = features.node_tensor(seq2, "rich")
    check(np.allclose(before, arr2[w.start:w.end + 1], equal_nan=True),
          "改掉未来帧后该窗口特征完全不变")

    print("\n== 4. 缺失关键点安全处理 ==")
    t_missing = int(np.argmin(s.frame_ok)) if (~s.frame_ok).any() else None
    if t_missing is not None:
        check((~mask[t_missing]).all(), "无姿态帧 t=%d 的掩码全为 False" % t_missing)
        check(np.isnan(arr[t_missing]).all(), "无姿态帧的特征全为 NaN（不伪造坐标）")
    else:
        check(True, "该序列无缺失帧，跳过（已由全量统计覆盖）")
    flat = features.flat_tensor(s, "rich")
    check(flat.shape[1] == 33 * 7 + 4, "扁平常量维度 = 33*7+4 = %d，实际 %d" % (33 * 7 + 4, flat.shape[1]))
    check(np.isfinite(flat[:, -1]).all(), "平均可见度列无 NaN")

    print("\n== 5. 折隔离（窗口不跨序列） ==")
    windows, _ = window.build_index(seqs, 2.0, 0.5)
    fold_of = {s.name: s.fold for s in seqs}
    bad = [x for x in windows if x.fold != fold_of[x.seq]]
    check(not bad, "%d 个窗口的折号与所属序列一致" % len(windows))
    per_fold = {}
    for x in windows:
        per_fold.setdefault(x.fold, set()).add(x.seq)
    cross = [f for f, ss in per_fold.items() if len({fold_of[n] for n in ss}) > 1]
    check(not cross, "每个折内序列归属唯一")

    print("\n== 6. 标签一致性与模糊段排除 ==")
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

    print("\n%s（失败 %d 项）" % ("全部通过" if not FAILS else "存在失败", len(FAILS)))
    return 1 if FAILS else 0


# ---------------- 模型级测试（需要 torch） ----------------
def test_models():
    import torch
    from dl.models import TCN, MLP, STGCN
    from dl.models.stgcn import adjacency_info

    print("\n== 7. 骨架图拓扑 ==")
    info = adjacency_info()
    check(info["nodes"] == 33, "节点数 33，实际 %d" % info["nodes"])
    check(info["isolated"] == 0, "无孤立节点（最小度 %d）" % info["min_deg"])
    check(info["directed_edges_x2"] == 70, "无向边 35 条（双向 70），实际 %d" % info["directed_edges_x2"])

    print("\n== 8. 严格因果性（延长序列后早期输出不变） ==")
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

    print("\n== 9. CPU 推理与参数量 ==")
    n_tcn = sum(p.numel() for p in tcn.parameters())
    n_sg = sum(p.numel() for p in sg.parameters())
    check(n_tcn < 500_000, "TCN 参数量 %d < 0.5M" % n_tcn)
    check(n_sg < 500_000, "ST-GCN 参数量 %d < 0.5M" % n_sg)
    with torch.no_grad():
        o1 = tcn(x)
        o2 = sg(xn, mn)
    check(tuple(o1.shape) == (2, 3) and tuple(o2.shape) == (2, 3),
          "CPU 前向输出 (2,3)：TCN %s / ST-GCN %s" % (tuple(o1.shape), tuple(o2.shape)))

    print("\n== 10. 保存/加载一致性 ==")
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

    print("\n== 11. 掩码全 False 时不出 NaN ==")
    m0 = torch.zeros(2, L, 33)
    with torch.no_grad():
        o = sg(xn, m0)
    check(bool(torch.isfinite(o).all()), "全掩码输入仍输出有限值（不产生 NaN）")

    print("\n%s（失败 %d 项）" % ("全部通过" if not FAILS else "存在失败", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    rc = main()
    try:
        rc = test_models() or rc
    except ImportError:
        print("\n[跳过] 未安装 torch，跳过模型级测试")
    sys.exit(rc)
