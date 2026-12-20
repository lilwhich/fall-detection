# -*- coding: utf-8 -*-
"""统一模型注册表：权重发现、配置核验、五折集成加载。

设计要点
--------
1. **规则模式不需要 torch**：本模块把 `import torch` 放在函数内，
   这样只跑规则系统时不需要装 PyTorch。
2. **不把 fold0 当唯一生产模型**：`acceptance/models/{mlp,tcn}/` 是交叉验证产出的
   5 折权重，每折都有自己的归一化参数。推理时逐折前向、概率平均，
   这是**新的推理配置**，不能用原单折 OOF 指标给它背书。
3. **核验不通过就明确报错**，不静默降级：状态分
   `ok` / `missing`（文件缺）/ `incompatible`（维度或配置不符）/ `error`（加载异常）。

用法::

    from dl import registry
    reg = registry.Registry()
    print(reg.status())                     # 每个模型的可用性
    est = reg.load("tcn")                   # 五折集成的轻量封装（CPU）
    probs = est.predict(X)                  # X (N, T, 235) 已按**该折**归一化？否——见下
"""
import copy
import io
import json
import os
import sys
import threading

import numpy as np

from . import config as C

# 期望的输入维度由特征层唯一决定，写死会漂：这里从代码算出来
def expected_dim(mode="rich"):
    from .data import features
    return len(features.channel_names(mode))


MODEL_LABELS = {"mlp": "MLP（非时序基线）", "tcn": "TCN（因果时序卷积）",
                "stgcn": "ST-GCN（实验性）"}
PROD_MODELS = ("mlp", "tcn")          # 演示可选；stgcn 仅作实验保留

# 权重集搜索顺序：优先用全量 70 段 nested（988 窗，跨机位 2.mp4 实测 MLP 0.999 / TCN 0.976），
# 其次验收子集 10 段 nested（152 窗），最后退回 outer（历史口径，指标偏乐观）。各套目录互不覆盖。
MODEL_SETS = ("models_full_nested", "models_nested", "models")

SET_LABEL = {
    "models_full_nested": "URFD 全量 70 段 nested（988 窗，内层选轮）",
    "models_nested": "验收子集 10 段 nested（152 窗，内层选轮）",
    "models": "验收子集 10 段 outer（152 窗，历史口径，测试折参与早停）",
}


def model_dir(name, set_name=None):
    """返回权重目录；set_name=None 时按 MODEL_SETS 顺序找第一个存在的。"""
    if set_name:
        return os.path.join(C.PKG, "acceptance", set_name, name)
    for s in MODEL_SETS:
        p = os.path.join(C.PKG, "acceptance", s, name)
        if os.path.isdir(p):
            return p
    return os.path.join(C.PKG, "acceptance", MODEL_SETS[-1], name)


def model_set_of(name):
    """返回实际命中的权重集名字（models_nested / models / None）。"""
    for s in MODEL_SETS:
        if os.path.isdir(os.path.join(C.PKG, "acceptance", s, name)):
            return s
    return None


def _read_json(path):
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


class Fold:
    """单折模型 + 该折的归一化参数。"""

    def __init__(self, name, k, model, mu, sd):
        self.name, self.k, self.model, self.mu, self.sd = name, k, model, mu, sd
        self._net = None
        self._net_key = None

    def normalize(self, X):
        """(N, T, F) 逐维标准化，NaN→0（与训练一致）。"""
        out = (X - self.mu) / self.sd
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _get_net(self):
        import torch
        from .models import MLP, TCN, STGCN
        cfg = self.cfg
        in_dim = int(self.train_in_dim)
        key = (cfg["model"], in_dim, cfg["ch"], cfg.get("drop", 0.3), id(self.model))
        if self._net is not None and self._net_key == key:
            return self._net
        if cfg["model"] == "tcn":
            net = TCN(in_dim, 3, ch=cfg["ch"], drop=cfg["drop"])
        elif cfg["model"] == "mlp":
            net = MLP(in_dim, 3, hidden=cfg["ch"] * 2, drop=cfg.get("drop", 0.3))
        elif cfg["model"] == "stgcn":
            net = STGCN(in_ch=in_dim, n_classes=3, widths=(cfg["ch"],) * 3, drop=cfg["drop"])
        else:
            raise ValueError("未知模型: %s" % cfg["model"])
        net.load_state_dict(self.model)
        net.eval()
        self._net = net
        self._net_key = key
        return net

    def probs(self, X, bs=64):
        import torch
        net = self._get_net()
        x = self.normalize(X)
        out = []
        with torch.no_grad():
            for i in range(0, len(x), bs):
                xb = torch.from_numpy(x[i:i + bs])
                out.append(torch.softmax(net(xb), dim=1).numpy())
        return np.concatenate(out, axis=0)

    cfg = None
    train_in_dim = None


class Ensemble:
    """五折集成：每折用各自 mu/sd 归一化后前向，概率取平均。"""

    def __init__(self, name, folds, meta):
        self.name, self.folds, self.meta = name, folds, meta
        self.win = float(meta["config"]["win"])
        self.stride = float(meta["config"]["stride"])
        self.mode = meta["config"].get("mode", "rich")
        self.weights_set = meta["config"].get("cv", "outer")
        self.cv = meta["config"].get("cv", "outer")

    def predict(self, X):
        ps = [f.probs(X) for f in self.folds]
        return np.mean(ps, axis=0), np.std(ps, axis=0)   # 均值 + 折间分歧


class Registry:
    """模型可用性查询与加载，带进程内缓存。"""

    def __init__(self):
        self._cache = {}
        self._check_cache = {}
        self._lock = threading.Lock()

    @staticmethod
    def _dir_signature(d, set_name):
        """生成权重目录的文件签名（mtime_ns + size），磁盘变更时缓存自动失效。"""
        if not os.path.isdir(d):
            return (set_name, None)
        names = ["metrics.json"]
        for k in range(5):
            names.append("fold%d.pt" % k)
            names.append("fold%d_norm.npz" % k)
        items = []
        for fn in names:
            p = os.path.join(d, fn)
            try:
                st = os.stat(p)
                items.append((fn, st.st_mtime_ns, st.st_size))
            except OSError:
                items.append((fn, None, None))
        return (set_name, tuple(items))

    @staticmethod
    def _base_info(name, d, set_name):
        return {"name": name, "label": MODEL_LABELS.get(name, name),
                "weights_set": set_name,
                "weights_set_label": SET_LABEL.get(set_name, "-"),
                "dir": os.path.relpath(d, C.PKG).replace("\\", "/") if os.path.isdir(d) else d,
                "available": False, "state": "missing", "reason": "", "folds": [],
                "expected_dim": expected_dim()}

    @staticmethod
    def _fill_meta(info, meta):
        cfg = meta.get("config") or {}
        info["config"] = {k: cfg.get(k) for k in ("model", "win", "stride", "mode", "ch", "drop")}
        info["trained_windows"] = meta.get("windows")
        ov = meta.get("overall") or {}
        ci = meta.get("macro_f1_ci95") or [None, None]
        info["deployed_cv"] = cfg.get("cv", "outer")
        info["deployed_subset"] = "验收子集 10 段" if cfg.get("seqs") else "URFD 全量 70 段"
        info["deployed_macro_f1"] = round(float(ov["macro_f1"]), 4) if "macro_f1" in ov else None
        info["deployed_ci95"] = [round(float(ci[0]), 4), round(float(ci[1]), 4)] if ci[0] is not None else None
        info["deployed_ms"] = meta.get("inference_ms_per_window")
        return cfg

    # ---------------- 状态检查 ----------------
    def _check_unlocked(self, name, keep_folds=False):
        """内部核验（调用方需持有 self._lock）；返回 (info, loaded_bundle_or_None)。"""
        d = model_dir(name)
        set_name = model_set_of(name)
        sig = self._dir_signature(d, set_name)
        if not keep_folds:
            cached = self._check_cache.get(name)
            if cached and cached[0] == sig:
                return copy.deepcopy(cached[1]), None

        info = self._base_info(name, d, set_name)
        if not os.path.isdir(d):
            info["reason"] = "权重目录不存在（需从 Release 下载 models-v1 或重新训练）"
            self._check_cache[name] = (sig, copy.deepcopy(info))
            return info, None

        mp = os.path.join(d, "metrics.json")
        if not os.path.isfile(mp):
            info["reason"] = "缺少 metrics.json，无法核验训练配置"
            self._check_cache[name] = (sig, copy.deepcopy(info))
            return info, None
        try:
            meta = _read_json(mp)
        except Exception as e:
            info["state"], info["reason"] = "error", "metrics.json 解析失败: %s" % e
            self._check_cache[name] = (sig, copy.deepcopy(info))
            return info, None

        cfg = self._fill_meta(info, meta)
        if cfg.get("model") != name:
            info["state"] = "incompatible"
            info["reason"] = "metrics.json 里的 model=%r 与目录名 %r 不符" % (cfg.get("model"), name)
            self._check_cache[name] = (sig, copy.deepcopy(info))
            return info, None

        folds_meta, loaded_folds, missing, bad = [], [], [], []
        exp = expected_dim(cfg.get("mode", "rich"))
        for k in range(5):
            pt = os.path.join(d, "fold%d.pt" % k)
            nz = os.path.join(d, "fold%d_norm.npz" % k)
            if not (os.path.isfile(pt) and os.path.isfile(nz)):
                missing.append(k)
                continue
            try:
                import torch
                ck = torch.load(pt, map_location="cpu")
                in_dim = int(ck.get("in_dim", -1))
                with np.load(nz) as z:
                    mu = z["mu"].astype(np.float32).copy() if keep_folds else z["mu"]
                    sd = z["sd"].astype(np.float32).copy() if keep_folds else z["sd"]
            except Exception as e:
                bad.append("fold%d 读取失败: %s" % (k, e))
                continue
            if in_dim != exp:
                bad.append("fold%d 的 in_dim=%d，特征层当前为 %d 维" % (k, in_dim, exp))
            elif len(mu) != exp or len(sd) != exp:
                bad.append("fold%d 的 mu/sd 长度 %d/%d ≠ %d" % (k, len(mu), len(sd), exp))
            else:
                folds_meta.append({"fold": k, "in_dim": in_dim,
                                   "win": ck.get("win", cfg.get("win")),
                                   "cv": ck.get("cv", "-")})
                if keep_folds:
                    f = Fold(name, k, ck["state"], mu, sd)
                    f.cfg = cfg
                    f.train_in_dim = in_dim
                    loaded_folds.append(f)

        info["folds"] = folds_meta
        if bad:
            info["state"] = "incompatible"
            info["reason"] = "；".join(bad[:3])
            self._check_cache[name] = (sig, copy.deepcopy(info))
            return info, None
        if missing:
            info["state"] = "missing"
            info["reason"] = "缺少第 %s 折的权重或归一化参数" % missing
            self._check_cache[name] = (sig, copy.deepcopy(info))
            return info, None

        info["state"], info["available"] = "ok", True
        info["reason"] = "%s；5 折权重与归一化参数齐备，输入维度 %d 与特征层一致" % (
            SET_LABEL.get(set_name, set_name), info["expected_dim"])
        self._check_cache[name] = (sig, copy.deepcopy(info))
        bundle = (loaded_folds, meta, sig) if keep_folds else None
        return info, bundle

    def check(self, name):
        """返回 {'name','available','state','reason',...}；state ∈ ok/missing/incompatible/error。"""
        with self._lock:
            info, _ = self._check_unlocked(name, keep_folds=False)
            return info

    def status(self):
        return {n: self.check(n) for n in MODEL_LABELS}

    # ---------------- 加载 ----------------
    def load(self, name):
        """加载五折集成；单遍读取并同步核验缓存，不可用时抛 RuntimeError。"""
        with self._lock:
            d = model_dir(name)
            set_name = model_set_of(name)
            sig = self._dir_signature(d, set_name)
            ens = self._cache.get(name)
            if ens is not None and getattr(ens, "_dir_sig", None) == sig:
                return ens
            cached = self._check_cache.get(name)
            if cached and cached[0] == sig and not cached[1]["available"]:
                raise RuntimeError("模型 %s 不可用（%s）：%s"
                                   % (name, cached[1]["state"], cached[1]["reason"]))
            info, bundle = self._check_unlocked(name, keep_folds=True)
            if not info["available"] or bundle is None:
                raise RuntimeError("模型 %s 不可用（%s）：%s"
                                   % (name, info["state"], info["reason"]))
            folds, meta, sig = bundle
            ens = Ensemble(name, folds, meta)
            ens._dir_sig = sig
            self._cache[name] = ens
            return ens

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._check_cache.clear()


# 进程内单例，供 app.py 使用
REGISTRY = Registry()


def _main():
    """命令行权重自检：与 /api/models 同源，缺权重时非 0 退出。

    用法: python -m dl.registry
    """
    st = REGISTRY.status()
    print("权重自检（与 GET /api/models 同源）")
    ok = 0
    for name in ("mlp", "tcn", "stgcn"):
        i = st.get(name)
        if not i:
            continue
        mark = {"ok": "OK  ", "missing": "缺  ", "incompatible": "不符", "error": "错误"}.get(i["state"], "?   ")
        folds = len(i.get("folds") or [])
        print("  %s %-6s state=%-12s 折=%d  权重集=%s"
              % (mark, name.upper(), i["state"], folds, i.get("weights_set_label") or "-"))
        if i["state"] != "ok" and i.get("reason"):
            print("       原因：%s" % i["reason"])
        if i["state"] == "ok" and name in ("mlp", "tcn"):
            ok += 1
    if ok:
        print("\n可用于推理的模型：%d 个（mlp / tcn）" % ok)
        return 0
    print("\n没有可用于推理的模型。下载：Release models-v1 的 "
          "fall-detection-models-nested-v1.zip，解压到 acceptance/models_nested/")
    return 1


if __name__ == "__main__":
    sys.exit(_main())
