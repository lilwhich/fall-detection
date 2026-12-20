# -*- coding: utf-8 -*-
"""统一训练入口（5 折按序列分组）。所有统计量只在训练折内估计。

用法::

    python -m dl.train --model tcn   --win 2.0 --stride 0.25 --epochs 80
    python -m dl.train --model mlp   --win 2.0 --stride 0.25
    python -m dl.train --model stgcn --win 2.0 --stride 0.25
    python -m dl.train --model tcn --folds 0 --epochs 3      # 冒烟

归一化：均值/标准差只用训练折；缺失（NaN）在标准化后填 0，并由掩码告诉模型「这里没有数据」。
"""
import argparse
import csv
import io
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from . import evaluate as E
from .data import pose_source, window
from .models import MLP, TCN, STGCN

NODE_MODELS = {"stgcn"}

# MediaPipe 33 点解剖学左右镜像配对（rich flat_tensor: 33*7 + 4 = 235）
_LR_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
    (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)
_LR_SWAP = list(range(33))
for _a, _b in _LR_PAIRS:
    _LR_SWAP[_a], _LR_SWAP[_b] = _b, _a


def augment_training_windows(X_raw, y_raw, mode="rich", seed=42):
    """仅在训练折内做骨架物理一致增强（绝不触碰验证/测试折）：
      1. 份 1：原始窗口；
      2. 份 2：解剖学左右镜像（交换左右关节 + x->1-x, vx->-vx, nx->-nx）；
      3. 份 3：随机镜像 + 轻微高斯坐标抖动 + 随机短窗遮挡丢帧（模拟 1–4 帧丢点）。
    当前支持 mode='rich'（7 通道 × 33 + 4 = 235 维）；其余模式原样返回。
    """
    if mode != "rich" or X_raw.ndim != 3 or X_raw.shape[-1] < 33 * 7:
        return X_raw, y_raw
    rng = np.random.default_rng(seed)
    n, t_len, _ = X_raw.shape
    c = 7

    def _flip_block(arr):
        blk = arr[:, :, :33 * c].reshape(len(arr), t_len, 33, c)[:, :, _LR_SWAP, :].copy()
        blk[:, :, :, 0] = 1.0 - blk[:, :, :, 0]   # x -> 1 - x
        blk[:, :, :, 3] = -blk[:, :, :, 3]        # vx -> -vx
        blk[:, :, :, 5] = -blk[:, :, :, 5]        # nx -> -nx
        out = arr.copy()
        out[:, :, :33 * c] = blk.reshape(len(arr), t_len, 33 * c)
        return out

    x_flip = _flip_block(X_raw)
    x_mix = X_raw.copy()
    for i in range(n):
        if rng.random() < 0.5:
            x_mix[i] = x_flip[i]
        if rng.random() < 0.6:
            blk = x_mix[i, :, :33 * c].reshape(t_len, 33, c)
            noise = rng.normal(0.0, 0.015, size=(t_len, 33, 2)).astype(np.float32)
            blk[:, :, 0:2] += noise
            blk[:, :, 5:7] += noise * 2.0
            x_mix[i, :, :33 * c] = blk.reshape(t_len, 33 * c)
        if rng.random() < 0.4 and t_len > 4:
            dlen = int(rng.integers(1, 5))
            d0 = int(rng.integers(0, t_len - dlen))
            x_mix[i, d0:d0 + dlen, :] = np.nan
    return (np.concatenate([X_raw, x_flip, x_mix], axis=0),
            np.concatenate([y_raw, y_raw, y_raw], axis=0))


def _seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def build_arrays(win_sec, stride, mode, min_pose, node=False, only=None):
    """only: 序列名白名单（验收子集用）。None = 全部 70 段。
    折划分仍来自 meta_fold 的 `--fold` 编号，按**原始视频**分组，不按帧随机划分。
    """
    seqs = pose_source.load_all()
    if only:
        keep = set(only)
        seqs = [s for s in seqs if s.name in keep]
        missing = keep - {s.name for s in seqs}
        if missing:
            raise KeyError("白名单里的序列不存在: %s" % sorted(missing))
    windows, dropped = window.build_index(seqs, win_sec, stride, min_pose)
    ds = window.WindowDataset(seqs, windows, mode=mode, flat=not node)

    if node:
        X, M = [], []
        for i in range(len(ds)):
            arr, mask, _, _ = ds[i]                      # (T,C,V), (T,V)
            X.append(arr.transpose(1, 0, 2))               # (T,C,V) -> (C,T,V)
            M.append(mask)
        X = np.stack(X).astype(np.float32)
        M = np.stack(M).astype(np.float32)
    else:
        X = np.stack([ds[i][0] for i in range(len(ds))]).astype(np.float32)
        M = None

    y = np.array([w.label for w in windows], dtype=np.int64)
    folds = np.array([w.fold for w in windows], dtype=np.int64)
    return seqs, windows, X, y, folds, dropped, M


def normalize_flat(Xtr, others):
    F = Xtr.shape[-1]
    flat = Xtr.reshape(-1, F)
    mu = np.nanmean(flat, axis=0)
    sd = np.nanstd(flat, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)

    def apply(A):
        out = (A - mu) / sd
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return mu, sd, apply(Xtr), [apply(o) for o in others]


def normalize_nodes(Xtr, Mtr, others):
    """每个通道一个标量均值/方差，只在训练折的有效节点上统计。"""
    c = Xtr.shape[1]
    flat = Xtr.transpose(0, 2, 3, 1).reshape(-1, c)
    mask = Mtr.reshape(-1, 1).astype(bool).repeat(c, axis=1)
    vals = flat[mask].reshape(-1, c)
    mu = np.nanmean(vals, axis=0)
    sd = np.nanstd(vals, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)

    def apply(A):
        out = (A - mu.reshape(1, c, 1, 1)) / sd.reshape(1, c, 1, 1)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return mu, sd, apply(Xtr), [apply(o) for o in others]


def make_model(name, in_dim, args):
    if name == "tcn":
        return TCN(in_dim, len(C.CLASS_NAMES), ch=args.ch, drop=args.drop)
    if name == "mlp":
        return MLP(in_dim, len(C.CLASS_NAMES), hidden=args.ch * 2, drop=args.drop)
    if name == "stgcn":
        return STGCN(in_ch=in_dim, n_classes=len(C.CLASS_NAMES),
                     widths=(args.ch, args.ch, args.ch), drop=args.drop)
    raise ValueError(name)


def predict(model, X, M=None, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs])
            mb = torch.from_numpy(M[i:i + bs]) if M is not None else None
            out.append(torch.softmax(model(xb, mb), dim=1).numpy())
    return np.concatenate(out, axis=0)


def _make_fit(args, Xtr, ytr, seed, Mtr=None):
    """构造模型 / 优化器 / 损失，供「早停训练」与「固定轮次重训」共用。"""
    _seed(seed)
    model = make_model(args.model,
                       Xtr.shape[1] if args.model in NODE_MODELS else Xtr.shape[-1], args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    cnt = np.bincount(ytr, minlength=len(C.CLASS_NAMES)).astype(np.float64)
    w = np.where(cnt > 0, cnt.sum() / (len(cnt) * np.maximum(cnt, 1)), 0.0)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    return model, opt, lossf


def _epoch_pass(model, opt, lossf, Xtr_t, ytr_t, Mtr_t, args):
    """跑一个 epoch，返回平均损失。"""
    model.train()
    perm = torch.randperm(len(Xtr_t))
    tot = 0.0
    for i in range(0, len(perm), args.bs):
        idx = perm[i:i + args.bs]
        opt.zero_grad()
        out = model(Xtr_t[idx], Mtr_t[idx] if Mtr_t is not None else None)
        loss = lossf(out, ytr_t[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        tot += float(loss.detach()) * len(idx)
    return tot / max(1, len(perm))


def train_fold(Xtr, ytr, Xva, yva, args, seed, Mtr=None, Mva=None):
    """早停训练：用 Xva / yva 选轮次。--cv outer 时 Xva 就是外层测试折（有偏，仅复现历史用）。"""
    model, opt, lossf = _make_fit(args, Xtr, ytr, seed, Mtr)
    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    Mtr_t = torch.from_numpy(Mtr) if Mtr is not None else None
    best = {"f1": -1.0, "epoch": -1, "state": None}
    hist, bad = [], 0

    for ep in range(1, args.epochs + 1):
        loss = _epoch_pass(model, opt, lossf, Xtr_t, ytr_t, Mtr_t, args)
        pva = predict(model, Xva, Mva)
        f1 = E.classification_metrics(yva, pva.argmax(1))["macro_f1"]
        hist.append({"epoch": ep, "loss": round(loss, 5), "val_macro_f1": f1})
        if ep % 5 == 0 or ep == 1:
            print("    fold%d ep%02d loss=%.4f val_macroF1=%.4f" % (seed - 100, ep, loss, f1),
                  flush=True)
        if f1 > best["f1"] + 1e-5:
            best = {"f1": f1, "epoch": ep,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best["state"])
    return model, best, hist


def train_fixed(Xtr, ytr, args, seed, epochs, Mtr=None):
    """固定轮次训练，不看任何验证集。嵌套交叉验证第二阶段用它重训完整训练折。"""
    model, opt, lossf = _make_fit(args, Xtr, ytr, seed, Mtr)
    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    Mtr_t = torch.from_numpy(Mtr) if Mtr is not None else None
    hist = []
    for ep in range(1, epochs + 1):
        loss = _epoch_pass(model, opt, lossf, Xtr_t, ytr_t, Mtr_t, args)
        hist.append({"epoch": ep, "loss": round(loss, 5)})
        if ep % 10 == 0 or ep == 1:
            print("      retrain ep%02d loss=%.4f" % (ep, loss), flush=True)
    return model, hist


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tcn", choices=["tcn", "mlp", "stgcn"])
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--stride", type=float, default=0.25)
    ap.add_argument("--mode", default="rich")
    ap.add_argument("--min-pose", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=-1, help="-1 = 全部 5 折")
    ap.add_argument("--cv", default="nested", choices=["nested", "outer"],
                    help="nested=内层验证选轮、外层重训后只测一次（推荐）；"
                         "outer=旧口径，外层测试折参与早停（有偏，仅用于复现历史结果）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--aug", action="store_true",
                    help="仅在训练折内启用骨架增强（解剖左右镜像 + 轻抖动 + 随机短窗遮挡）")
    ap.add_argument("--seqs", default=None,
                    help="序列名清单文件（每行一个），用于验收子集；缺省 = 全部 70 段")
    args = ap.parse_args()

    only = None
    if args.seqs:
        with open(args.seqs, encoding="utf-8") as f:
            only = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        print("子集模式: %d 段视频" % len(only))

    node = args.model in NODE_MODELS
    t0 = time.time()
    seqs, windows, X, y, folds, dropped, M = build_arrays(
        args.win, args.stride, args.mode, args.min_pose, node=node, only=only)
    print("窗口 %d | 形状 %s | 丢弃 %s" % (len(windows), X.shape, dropped))
    print("交叉验证口径: %s%s" % (args.cv,
          "（外层测试折不参与选轮）" if args.cv == "nested"
          else "（旧口径：外层测试折参与早停，指标偏乐观）"))
    print("类别分布:", {C.CLASS_NAMES[i]: int((y == i).sum()) for i in range(3)})

    # 目录名带 cv 口径，避免与历史（outer）结果混在一起；同一秒内重跑也加序号防覆盖
    run = os.path.join(C.OUT_DIR, "%s_%s_win%.1f_s%.2f_%s_%s%s"
                       % (time.strftime("%Y%m%d_%H%M%S"), args.model,
                          args.win, args.stride, args.mode, args.cv,
                          ("_" + args.tag) if args.tag else ""))
    _base, _n = run, 1
    while os.path.isdir(run):                     # 绝不覆盖历史实验目录
        run = "%s_r%d" % (_base, _n)
        _n += 1
    os.makedirs(run, exist_ok=True)

    fold_ids = sorted(set(folds.tolist())) if args.folds < 0 else [args.folds]
    all_folds = sorted(set(folds.tolist()))
    oof = np.full((len(y), 3), np.nan, dtype=np.float32)
    fold_rows, hist_all = [], {}

    for k in fold_ids:
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        if len(va) == 0 or len(tr) == 0:
            continue

        best_epoch, inner_info = None, {}
        if args.cv == "nested":
            # ---- 内层：在外层训练折内部再切一次，用「内层验证折」选轮次 ----
            inner_cands = [f for f in all_folds if f != k]
            if len(inner_cands) < 2:
                raise SystemExit("nested 交叉验证至少需要 3 个折（当前只有 %d 个）" % len(all_folds))
            inner_k = all_folds[(all_folds.index(k) + 1) % len(all_folds)]
            if inner_k == k:                      # 只有一个折时退化，取第一个候选
                inner_k = inner_cands[0]
            in_tr = np.where((folds != k) & (folds != inner_k))[0]
            in_va = np.where(folds == inner_k)[0]
            if len(in_tr) == 0 or len(in_va) == 0:
                raise SystemExit("折%d 的内层划分失败（训练 %d / 验证 %d）"
                                 % (k, len(in_tr), len(in_va)))
            if node:
                mu_i, sd_i, Xin_tr, (Xin_va,) = normalize_nodes(X[in_tr], M[in_tr], [X[in_va]])
                Min_tr, Min_va = M[in_tr], M[in_va]
                yin_tr = y[in_tr]
            else:
                Xitr_raw, yin_tr = (augment_training_windows(X[in_tr], y[in_tr], args.mode, seed=200 + k)
                                    if args.aug else (X[in_tr], y[in_tr]))
                mu_i, sd_i, Xin_tr, (Xin_va,) = normalize_flat(Xitr_raw, [X[in_va]])
                Min_tr = Min_va = None
            print("  折%d 内层: 训练折%s / 验证折%d（%d/%d 窗口%s）"
                  % (k, [f for f in inner_cands if f != inner_k], inner_k,
                     len(Xin_tr), len(in_va), "，含增强" if args.aug else ""), flush=True)
            _, best_in, hist_in = train_fold(Xin_tr, yin_tr, Xin_va, y[in_va], args,
                                             seed=100 + k, Mtr=Min_tr, Mva=Min_va)
            best_epoch = best_in["epoch"]
            inner_info = {"inner_fold": inner_k, "inner_val_macro_f1": round(best_in["f1"], 4)}

            # ---- 外层：用内层选出的轮数，在完整外层训练折重训（不再看任何验证集）----
            if node:
                mu, sd, Xtr, (Xva,) = normalize_nodes(X[tr], M[tr], [X[va]])
                Mtr, Mva = M[tr], M[va]
                ytr_use = y[tr]
            else:
                Xtr_raw, ytr_use = (augment_training_windows(X[tr], y[tr], args.mode, seed=500 + k)
                                    if args.aug else (X[tr], y[tr]))
                mu, sd, Xtr, (Xva,) = normalize_flat(Xtr_raw, [X[va]])
                Mtr = Mva = None
            print("  折%d 外层重训 %d 轮（归一化只用训练折 %d 个窗口）"
                  % (k, best_epoch, len(Xtr)), flush=True)
            model, hist = train_fixed(Xtr, ytr_use, args, seed=700 + k,
                                      epochs=max(1, best_epoch), Mtr=Mtr)
            hist = hist_in + hist
        else:
            # 旧口径：直接用外层测试折早停（有偏，仅用于复现历史结果）
            if node:
                mu, sd, Xtr, (Xva,) = normalize_nodes(X[tr], M[tr], [X[va]])
                Mtr, Mva = M[tr], M[va]
            else:
                mu, sd, Xtr, (Xva,) = normalize_flat(X[tr], [X[va]])
                Mtr = Mva = None
            model, best_out, hist = train_fold(Xtr, y[tr], Xva, y[va], args, seed=100 + k,
                                               Mtr=Mtr, Mva=Mva)
            best_epoch = best_out["epoch"]

        p = predict(model, Xva, Mva)
        oof[va] = p
        m = E.classification_metrics(y[va], p.argmax(1))
        row = {"fold": k, "n_train": len(tr), "n_val": len(va),
               "best_epoch": best_epoch, "cv": args.cv,
               # 注意：nested 时下面这行是**外层测试折**的分数，不是选轮用的分数
               "test_macro_f1": round(m["macro_f1"], 4),
               "test_acc": round(m["accuracy"], 4),
               "fall_recall": round(m["fall_recall"], 4),
               "lying_false_fall": round(m["lying_false_fall_rate"], 4)}
        row.update(inner_info)
        fold_rows.append(row)
        hist_all[str(k)] = hist
        torch.save({"state": model.state_dict(),
                    "in_dim": int(X.shape[1] if node else X.shape[-1]),
                    "cv": args.cv, "model": args.model,
                    "win": args.win, "stride": args.stride, "mode": args.mode,
                    "ch": args.ch, "drop": args.drop, "fold": k},
                   os.path.join(run, "fold%d.pt" % k))
        np.savez(os.path.join(run, "fold%d_norm.npz" % k), mu=mu, sd=sd)
        # 每折完成即落盘，进程若被中断也能保住已完成部分
        with io.open(os.path.join(run, "folds.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("  折%d: n_train=%d n_val=%d epoch=%d 测试折 macroF1=%.4f fall_recall=%.4f"
              % (k, len(tr), len(va), best_epoch, m["macro_f1"], m["fall_recall"]))

    mask = ~np.isnan(oof[:, 0])
    yt, yp = y[mask], oof[mask].argmax(1)
    gs = np.array([w.seq for w in windows])[mask]
    overall = E.classification_metrics(yt, yp)
    ci = E.bootstrap_ci(yt, yp, gs)
    ev = E.event_level(seqs, [w for w, m_ in zip(windows, mask) if m_], oof[mask])

    # 在线推理耗时（batch=1）
    ck = torch.load(os.path.join(run, "fold%d.pt" % fold_ids[0]), map_location="cpu")
    model = make_model(args.model, ck["in_dim"], args)
    model.load_state_dict(ck["state"])
    model.eval()
    first = np.where(mask)[0][0]
    xb = torch.from_numpy(X[first][None])
    mb = torch.from_numpy(M[first][None]) if M is not None else None
    with torch.no_grad():
        for _ in range(5):
            model(xb, mb)
        t1 = time.time()
        for _ in range(50):
            model(xb, mb)
    per_win_ms = (time.time() - t1) / 50 * 1000

    summary = {
        "config": vars(args),
        "windows": len(windows), "dropped": dropped,
        "classes": {C.CLASS_NAMES[i]: int((y == i).sum()) for i in range(3)},
        "overall": overall,
        "macro_f1_ci95": ci,
        "event_level": ev,
        "per_fold": fold_rows,
        "params": sum(p.numel() for p in model.parameters()),
        "inference_ms_per_window": round(per_win_ms, 2),
        "train_seconds": round(time.time() - t0, 1),
    }

    with io.open(os.path.join(run, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with io.open(os.path.join(run, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist_all, f, ensure_ascii=False, indent=1)
    with io.open(os.path.join(run, "oof.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seq", "end_frame", "y_true", "p_normal", "p_fall", "p_lying", "fold"])
        for i, w in enumerate(windows):
            if mask[i]:
                wr.writerow([w.seq, w.end, int(y[i])] +
                            [round(float(v), 5) for v in oof[i]] + [int(w.fold)])

    print("\n=== 汇总 ===")
    print("macro F1 %.4f (95%% CI %.4f~%.4f) | acc %.4f | fall_recall %.4f"
          % (overall["macro_f1"], ci[0], ci[1], overall["accuracy"], overall["fall_recall"]))
    print("主动躺下被判跌倒: %.1f%%" % (100 * overall["lying_false_fall_rate"]))
    print("事件级: 检出 %d/%d (%.1f%%) | ADL 误报 %d 次 / %.2f h = %.2f FA/h | 延迟中位 %s s"
          % (ev["detected"], ev["fall_sequences"], 100 * ev["detection_rate"],
             ev["false_events"], ev["adl_hours"], ev["false_alarms_per_hour"], ev["median_latency_s"]))
    print("参数 %d | 单窗推理 %.2f ms | 总耗时 %.1fs" % (summary["params"], per_win_ms, summary["train_seconds"]))
    print("输出: %s" % run)


if __name__ == "__main__":
    main()
