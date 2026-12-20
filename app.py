# -*- coding: utf-8 -*-
"""
跌倒检测演示台 · 本地服务
    静态页面 + 视频列表 + 上传新视频 + 后台处理队列(带进度) + 删除
    + 三种检测模式：规则 / MLP / TCN（深度学习为真实权重推理）

启动: python app.py [端口]
     默认 http://127.0.0.1:8765
"""
import os, re, sys, json, time, uuid, queue, subprocess, threading, traceback, mimetypes, urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

import pipeline
from dl import registry as REG

BASE = pipeline.BASE
VIDEOS = pipeline.VIDEOS
OUTPUT = pipeline.OUTPUT
DEMODIR = pipeline.DEMODIR

JOBS = {}
JOBS_LOCK = threading.Lock()        # 保护 JOBS 读写与清理
JOB_Q = queue.Queue()
OUTPUT_LOCK = threading.Lock()      # 处理任务串行执行，避免抢 CPU

MAX_UPLOAD = 300 * 1024 * 1024      # 单个上传上限 300 MB
ALLOWED_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
JOB_KEEP = 50                       # 内存里最多保留的作业记录数
JOB_TTL = 3600                      # 完成超过 1 小时的作业记录清理掉
LOG_PATH = os.path.join(OUTPUT, "inference_log.jsonl")


def _log_event(rec):
    """推理日志落盘（JSON Lines），每段视频每次处理一条。"""
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _prune_jobs_locked():
    """清掉完成很久的作业记录，避免长期运行内存里堆满（调用方需持有 JOBS_LOCK）。"""
    now = time.time()
    dead = [k for k, j in JOBS.items()
            if j.get("finished") and now - j["finished"] > JOB_TTL]
    for k in dead:
        JOBS.pop(k, None)
    if len(JOBS) > JOB_KEEP:
        for k, _ in sorted(JOBS.items(), key=lambda kv: kv[1]["created"])[:len(JOBS) - JOB_KEEP]:
            if JOBS[k].get("finished"):
                JOBS.pop(k, None)


def _public_job(j):
    """返回给 HTTP 接口的作业视图：不暴露完整 traceback，只保留错误摘要。"""
    return {k: v for k, v in j.items() if k != "trace"}


# ---------------------------------------------------------------- 任务队列
def new_job(name, path, kind="process", models=()):
    jid = "j" + uuid.uuid4().hex[:10]
    rec = {"id": jid, "name": name, "path": path, "kind": kind,
           "models": list(models), "state": "queued",
           "progress": 0.0, "stage": "排队中", "error": None,
           "created": time.time(), "finished": None, "meta": None}
    with JOBS_LOCK:
        JOBS[jid] = rec
        _prune_jobs_locked()
    JOB_Q.put(jid)
    return jid


def job_worker():
    while True:
        jid = JOB_Q.get()
        with JOBS_LOCK:
            job = JOBS.get(jid)
            if not job:
                continue
            job["state"] = "running"
            kind, name, path, models = job["kind"], job["name"], job["path"], tuple(job["models"])
        t0 = time.time()
        try:
            def cb(frac, stage, _jid=jid):
                with JOBS_LOCK:
                    j = JOBS.get(_jid)
                    if j:
                        j["progress"] = round(float(frac), 3)
                        j["stage"] = stage

            if kind == "infer":
                data = _infer_one(name, path, models[0])
                meta = {"name": data.get("name"), "dl": data.get("dl"), "hybrid": data.get("hybrid")}
            else:
                with OUTPUT_LOCK:
                    data = pipeline.process(path, cb, dl_models=models)
                meta = {
                    "name": data["name"], "duration": data["duration"],
                    "w": data["meta"]["w"], "h": data["meta"]["h"],
                    "fps": data["meta"]["fps"], "frames": data.get("frames"),
                    "fall_count": data["fall_count"],
                    "events": data["events"],
                    "elapsed": data["meta"]["elapsed"],
                    "dl": data.get("dl") or {},
                }
            with JOBS_LOCK:
                j = JOBS.get(jid)
                if j:
                    j["meta"] = meta
                    j["progress"], j["stage"], j["state"] = 1.0, "完成", "done"
            _log_event({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "job": jid,
                        "kind": kind, "video": name,
                        "models": list(models),
                        "elapsed_s": round(time.time() - t0, 2),
                        "ok": True})
        except Exception as e:
            err_summary = f"{type(e).__name__}: {e}"
            tb = traceback.format_exc()[-1200:]
            with JOBS_LOCK:
                j = JOBS.get(jid)
                if j:
                    j["state"] = "error"
                    j["error"] = err_summary
                    j["stage"] = "失败"
            print(f"[JOB ERROR] {jid}\n{tb}")
            _log_event({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "job": jid,
                        "kind": kind, "video": name,
                        "models": list(models),
                        "elapsed_s": round(time.time() - t0, 2), "ok": False,
                        "error": err_summary})
        finally:
            with JOBS_LOCK:
                j = JOBS.get(jid)
                if j:
                    j["finished"] = time.time()


def _infer_one(name, path, model):
    """对已入库视频补跑单个深度模型，复用关键点缓存并同步重算 hybrid 融合结论。"""
    import dl.infer as DI
    kp_cache = os.path.join(OUTPUT, "_kpcache", name + ".json")
    r = DI.infer_video(path, model=model, kp_cache=kp_cache)
    dj = os.path.join(DEMODIR, name + ".json")
    data = {}
    if os.path.isfile(dj):
        with open(dj, encoding="utf-8") as f:
            data = json.load(f)
    data.setdefault("dl", {})[model] = r
    hybrid_result = None
    try:
        from dl import fusion as DF
        hybrid_result = DF.fuse_rule_and_dl(data.get("events") or [], data["dl"], min_win_cov=0.50)
    except Exception as e:
        hybrid_result = {"mode": "hybrid", "error": "%s: %s" % (type(e).__name__, e),
                         "events": [], "rejected": [], "fall_count": 0}
    data["hybrid"] = hybrid_result
    os.makedirs(DEMODIR, exist_ok=True)
    tmp = dj + ".%s.tmp" % uuid.uuid4().hex[:8]
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, dj)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return {"name": name, "dl": {model: r}, "hybrid": hybrid_result}


threading.Thread(target=job_worker, daemon=True).start()


# ---------------------------------------------------------------- 业务接口


def _pick_models(raw):
    """把前端传来的模型选择规整成白名单内的元组。默认空 = 只跑规则系统。"""
    if not raw:
        return ()
    if isinstance(raw, str):
        raw = [x for x in re.split(r"[,\s]+", raw) if x]
    out = []
    for m in raw:
        m = str(m).strip().lower()
        if m in REG.PROD_MODELS and m not in out:
            out.append(m)
    return tuple(out)


def safe_join(rel):
    """把 URL 相对路径解析成 BASE 下的绝对路径；越界返回 None。

    不用 `str.startswith` 判断：`/a/bc` 与 `/a/b` 会误判为同前缀，
    这里用 commonpath 做真正的路径包含检查。
    """
    try:
        full = os.path.abspath(os.path.join(BASE, rel))
        if os.path.commonpath([full, BASE]) != BASE:
            return None
    except (ValueError, OSError):
        return None
    return full


ACC_DIR = os.path.join(BASE, "acceptance")
_ACC_CACHE = {}


def _acc_pick(*names):
    """在 acceptance/ 里按顺序挑第一个存在的文件，返回可直接下载的 URL。

    用于兼容两种命名：本机中文名（便于交付）与包内 ASCII 名（避免 zip 编码损坏）。
    """
    for n in names:
        if os.path.isfile(os.path.join(ACC_DIR, n)):
            return "/acceptance/" + urllib.parse.quote(n)
    return None


def acceptance_payload():
    """验收交付数据的只读摘要：10 段视频清单、逐帧指标预览、模型结果、文件下载路径。

    数据源是 acceptance/manifest.json 与 acceptance/models/*/metrics.json，
    均为真实运行产物；文件缺失时返回空表而不是编造。
    """
    key = "payload"
    if key in _ACC_CACHE:
        return _ACC_CACHE[key]

    man_path = os.path.join(ACC_DIR, "manifest.json")
    if not os.path.isfile(man_path):
        return {"ready": False, "hint": "未找到 acceptance/manifest.json，请先运行 python -m dl.acceptance"}
    with open(man_path, encoding="utf-8") as f:
        man = json.load(f)

    models = []
    for sub, label in (("mlp", "MLP（1.0s 窗）"), ("tcn", "TCN（1.0s 窗）")):
        # 与 dl/registry 同序：优先 models_nested（可信），没有再退回 models（历史 outer）
        got = None
        for set_name in ("models_nested", "models"):
            p = os.path.join(ACC_DIR, set_name, sub, "metrics.json")
            if os.path.isfile(p):
                got = (set_name, p)
                break
        if not got:
            continue
        set_name, p = got
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        ci = m.get("macro_f1_ci95") or [0, 0]
        models.append({
            "name": label, "windows": m["windows"],
            "weights_set": set_name,
            "cv": (m.get("config") or {}).get("cv", "outer"),
            "macro_f1": round(m["overall"]["macro_f1"], 4),
            "ci": [round(ci[0], 4), round(ci[1], 4)],
            "acc": round(m["overall"]["accuracy"], 4),
            "fall_recall": round(m["overall"]["fall_recall"], 4),
            "lying_as_fall": round(m["overall"]["lying_false_fall_rate"], 4),
            "params": m["params"], "ms": m["inference_ms_per_window"],
        })

    rule = []
    rp = os.path.join(ACC_DIR, "rule10.json")
    if os.path.isfile(rp):
        with open(rp, encoding="utf-8") as f:
            for x in json.load(f):
                rule.append({"video_id": x["video_id"], "seq": x["seq"],
                             "class": x["class"], "n_events": x["n_events"]})

    frames_head = []
    fp = os.path.join(ACC_DIR, "frames_acceptance.csv")
    if os.path.isfile(fp):
        import csv
        with open(fp, encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i >= 24:
                    break
                frames_head.append(row)

    cols = [d["column"] for d in man.get("metric_doc", [])]
    zh = {d["column"]: d["name_zh"] for d in man.get("metric_doc", [])}
    payload = {
        "ready": True,
        "generated_at": man.get("generated_at"),
        "dataset": man.get("dataset"),
        "selection_rule": man.get("selection_rule"),
        "label_source": man.get("label_source"),
        "frames_total": man.get("frames_total"),
        "videos": man.get("videos", []),
        "models": models,
        "rule": rule,
        "frames_head": frames_head,
        "frame_cols": cols,
        "frame_cols_zh": zh,
        "files": {
            "xlsx": _acc_pick("跌倒检测_验收交付.xlsx", "acceptance_delivery.xlsx"),
            "frames": "/acceptance/frames_acceptance.csv",
            "summary": "/acceptance/videos_summary.csv",
        },
    }
    _ACC_CACHE[key] = payload
    return payload


SYS_START = time.time()

# 规则系统参数的中文说明（只做展示，取值一律读 fall_detect.CFG，不在前端写死）
_PARAM_DOC = [
    ("asp_tall", "A 路宽高比 < 该值视为高瘦（站立/行走）"),
    ("asp_wide", "A 路宽高比 > 该值视为矮胖（横躺）"),
    ("lie_frames", "矮胖形态需连续持续的帧数"),
    ("hip_rise", "髋部 y 相对上升阈值（下坠证据）"),
    ("b_wide", "B 路前景框宽高比越界阈值"),
    ("b_wide_frames", "B 路矮胖持续帧数"),
    ("b_cy_rise", "B 路质心下坠阈值（占画面高比例）"),
    ("b_soft", "边缘兜底：明显变横但未达阈值的宽高比"),
    ("b_hold_sec", "边缘证据需持续的秒数"),
    ("e_gate", "是否启用帧差能量门控"),
    ("e_ratio", "能量峰值比阈值（事件前 1s 峰值 / 前 2~3s 基线中位数）"),
    ("e_drop", "前景质心下沉阈值（占画面高比例）"),
    ("e_mode", "门控组合方式：or / and / ratio / drop"),
]


def _pkg_version(dist, module=None):
    """读依赖版本；优先走包元数据，取不到再退到模块 __version__。"""
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:
        pass
    if module:
        try:
            import importlib
            m = importlib.import_module(module)
            return getattr(m, "__version__", None)
        except Exception:
            return None
    return None


def system_payload():
    """运行环境与依赖的只读快照（页面 F 用）。

    不返回个人绝对路径：BASE 内的路径一律给相对路径，BASE 外的外部数据集只报
    「是否已配置」，避免把本机目录结构带进前端或截图。
    """
    import platform
    import fall_detect as FD
    from dl import config as DLC

    def rel(full):
        try:
            common = os.path.commonpath([os.path.abspath(full), BASE])
        except ValueError:
            return None
        if common != BASE:
            return None
        r = os.path.relpath(full, BASE).replace("\\", "/")
        return "." if r == "." else r

    def path_item(key, label, full):
        r = rel(full)
        if r is None:
            return {"key": key, "label": label, "path": "（外部路径已隐藏）",
                    "exists": os.path.exists(full)}
        return {"key": key, "label": label, "path": r, "exists": os.path.exists(full)}

    weights_dir = os.path.join(ACC_DIR, "models_full_nested")
    if not os.path.isdir(weights_dir):
        weights_dir = os.path.join(ACC_DIR, "models_nested")
    if not os.path.isdir(weights_dir):
        weights_dir = os.path.join(ACC_DIR, "models")

    paths = [
        path_item("base", "包根目录", BASE),
        path_item("videos", "视频目录", VIDEOS),
        path_item("output", "输出目录", OUTPUT),
        path_item("demo", "演示 JSON", DEMODIR),
        path_item("acceptance", "验收产物", ACC_DIR),
        path_item("weights", "模型权重", weights_dir),
        path_item("schema", "特征规范", os.path.join(BASE, "feature_schema.json")),
        path_item("folds", "折划分", os.path.join(DLC.PKG, "data", "folds.csv")),
    ]

    checks = []

    def add_check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    try:
        import cv2
        add_check("OpenCV 视频解码", True, "cv2 " + str(cv2.__version__))
    except Exception as e:
        add_check("OpenCV 视频解码", False, "%s: %s" % (type(e).__name__, e))

    # FFmpeg 不在 PATH 时，上传会被误报成「视频无法解码」，所以这里必须先自检
    try:
        rc, out, err = pipeline.run_capture(["ffprobe", "-version"], timeout=8)
        first = (out or "").splitlines()[0] if out else ""
        add_check("FFmpeg / ffprobe", rc == 0 and bool(first),
                  first or ("可执行但无输出" if rc == 0 else (err or "执行失败")[:120]))
    except FileNotFoundError:
        add_check("FFmpeg / ffprobe", False, "未找到 ffprobe，上传与视频探测均不可用")
    except Exception as e:
        add_check("FFmpeg / ffprobe", False, "%s: %s" % (type(e).__name__, e))

    try:
        import mediapipe as mp  # noqa: F401
        add_check("MediaPipe Pose", True, "mediapipe " + str(getattr(mp, "__version__", "?")))
    except Exception as e:
        add_check("MediaPipe Pose", False, "%s: %s" % (type(e).__name__, e))

    try:
        import torch
        add_check("PyTorch CPU 前向", True,
                  "torch %s · 线程 %d" % (getattr(torch, "__version__", "?"),
                                         torch.get_num_threads()))
    except Exception as e:
        add_check("PyTorch CPU 前向", False, "%s: %s" % (type(e).__name__, e))

    for m, label in (("mlp", "MLP 权重"), ("tcn", "TCN 权重")):
        st = REG.REGISTRY.check(m)
        add_check(label, st["available"], st["reason"])

    add_check("验收逐帧 CSV",
              os.path.isfile(os.path.join(ACC_DIR, "frames_acceptance.csv")),
              "acceptance/frames_acceptance.csv")
    add_check("实验档案",
              os.path.isfile(os.path.join(ACC_DIR, "experiments_archive.json")),
              "acceptance/experiments_archive.json")
    add_check("特征规范",
              os.path.isfile(os.path.join(BASE, "feature_schema.json")),
              "feature_schema.json")

    ds_ok = os.path.isdir(DLC.URFD)
    ds_inside = rel(DLC.URFD) is not None
    add_check("URFD 数据目录", ds_ok,
              ("包内 data/urfd" if ds_inside else "外部路径（已隐藏）") if ds_ok
              else "未找到，训练/评测不可用")

    pkgs = []
    for dist, mod, label in (
        ("opencv-python", "cv2", "opencv-python"),
        ("mediapipe", "mediapipe", "mediapipe"),
        ("torch", "torch", "torch"),
        ("numpy", "numpy", "numpy"),
        ("openpyxl", "openpyxl", "openpyxl"),
        ("scikit-learn", "sklearn", "scikit-learn"),
        ("pillow", "PIL", "pillow"),
    ):
        v = _pkg_version(dist, mod)
        if v:
            pkgs.append({"name": label, "version": v})

    threads = "—"
    device = "CPU"
    try:
        import torch
        threads = str(torch.get_num_threads())
        device = "CPU（torch.device('cpu')）"
    except Exception:
        pass

    params = []
    for k, desc in _PARAM_DOC:
        if k in FD.CFG:
            params.append({"name": k, "value": str(FD.CFG[k]), "desc": desc})

    return {
        "ok": True,
        "server": "FallDemo/2.0",
        "python": platform.python_version(),
        "platform": "%s %s" % (platform.system(), platform.release()),
        "machine": platform.machine(),
        "cpu_count": threads if threads != "—" else os.cpu_count(),
        "device": device,
        "pid": os.getpid(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(SYS_START)),
        "uptime_s": round(time.time() - SYS_START, 1),
        "packages": pkgs,
        "paths": paths,
        "checks": checks,
        "params": params,
    }


def _video_labels():
    """读取 videos/labels.json（素材真实标签与来源）。

    登记表独立于 demo JSON：处理流程会重写 demo JSON，写在里面的标注会被覆盖。
    文件缺失或格式异常时返回空表，前端不显示标签，不影响列表本身。
    """
    p = os.path.join(VIDEOS, "labels.json")
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    return {k: v for k, v in raw.items()
            if isinstance(v, dict) and not k.startswith("_")}


def _acceptance_subset_seqs():
    """返回 10 段验收子集的序列名集合（如 fall-20-cam0 / adl-35-cam0），供前端标注非盲测样本。"""
    p = os.path.join(ACC_DIR, "manifest.json")
    if not os.path.isfile(p):
        return set()
    try:
        with open(p, encoding="utf-8") as f:
            man = json.load(f)
        return {v.get("seq") for v in man.get("videos", []) if v.get("seq")}
    except Exception:
        return set()


def list_videos():
    items = []
    if not os.path.isdir(DEMODIR):
        return items
    labels = _video_labels()
    subset_seqs = _acceptance_subset_seqs()
    for fn in os.listdir(DEMODIR):
        if not fn.endswith(".json"):
            continue
        fp = os.path.join(DEMODIR, fn)
        try:
            with open(fp, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        name = d.get("name") or fn[:-5]
        bare = name[5:] if name.startswith("urfd-") else name

        def exists(rel):
            return bool(rel) and os.path.isfile(os.path.join(BASE, rel))

        items.append({
            "id": name,
            "name": name,
            "video": d.get("video") or f"videos/{name}.mp4",
            "feature": d.get("feature"),
            "sidebyside": d.get("sidebyside"),
            "poster": d.get("poster"),
            "feature_poster": d.get("feature_poster"),
            "has_feature": exists(d.get("feature")),
            "has_sidebyside": exists(d.get("sidebyside")),
            "duration": d.get("duration", 0),
            "fps": d.get("fps", 0),
            "w": d.get("w", 0), "h": d.get("h", 0),
            "fall_count": d.get("fall_count", 0),
            "confirmed_count": len([e for e in (d.get("events") or [])
                                    if e.get("gate") != "未参与"]),
            "events": d.get("events", []),
            "segments": d.get("segments", []),
            "created": d.get("created") or os.path.getmtime(fp),
            # 真实标签仅来自人工登记表；未登记的（含用户上传）不返回，前端不显示
            "truth": (labels.get(name) or {}).get("truth"),
            "truth_label": (labels.get(name) or {}).get("truth_label"),
            "source": (labels.get(name) or {}).get("source"),
            "note": (labels.get(name) or {}).get("note"),
            "in_acceptance_subset": (name in subset_seqs) or (bare in subset_seqs),
        })

    def sort_key(it):
        # 数字名(1/2)按序在前；有真值登记的按「跌倒 → 日常 → 名称」；
        # 其余（用户上传的）仍按新到旧，避免刚上传的沉到列表底部
        n = it["id"]
        if n.isdigit():
            return (0, int(n), "")
        if it.get("truth"):
            return (1, {"fall": 0, "adl": 1}.get(it["truth"], 2), n)
        return (2, 0, -it["created"])

    items.sort(key=sort_key)
    return items


def delete_video(name):
    name = pipeline.safe_name(name)
    victims = [
        os.path.join(VIDEOS, name + ".mp4"),
        os.path.join(DEMODIR, name + ".json"),
        os.path.join(OUTPUT, name + "_sidebyside.mp4"),
        os.path.join(OUTPUT, name + "_feature.mp4"),
        os.path.join(OUTPUT, name + "_poster.jpg"),
        os.path.join(OUTPUT, name + "_feature_poster.jpg"),
        os.path.join(OUTPUT, "_kpcache", name + ".json"),
    ]
    removed = []
    for p in victims:
        if os.path.isfile(p):
            os.remove(p)
            removed.append(os.path.relpath(p, BASE).replace("\\", "/"))
    return removed


# ---------------------------------------------------------------- HTTP
class Handler(SimpleHTTPRequestHandler):
    server_version = "FallDemo/2.0"

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=BASE, **kw)

    # --- 响应助手 ---
    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _parse_content_length(self):
        raw = self.headers.get("Content-Length")
        if raw is None or raw == "":
            return 0
        try:
            n = int(raw)
        except ValueError:
            return None
        return n if n >= 0 else None

    def read_json(self):
        n = self._parse_content_length()
        if n is None:
            return None
        if n == 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:
            return {}

    # --- GET ---
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/ping":
            return self.send_json({"ok": True, "videos": len(list_videos())})
        if path == "/api/videos":
            return self.send_json({"videos": list_videos()})
        if path == "/api/jobs":
            with JOBS_LOCK:
                js = [_public_job(j) for j in sorted(JOBS.values(), key=lambda j: j["created"], reverse=True)[:20]]
            return self.send_json({"jobs": js})
        if path == "/api/job":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            jid = (q.get("id") or [""])[0]
            with JOBS_LOCK:
                j = JOBS.get(jid)
                pub = _public_job(j) if j is not None else None
            if pub is None:
                return self.send_json({"error": "no such job"}, 404)
            return self.send_json(pub)
        if path == "/api/acceptance":
            return self.send_json(acceptance_payload())
        if path == "/api/system":
            return self.send_json(system_payload())
        if path == "/api/models":
            return self.send_json({"models": REG.REGISTRY.status(),
                                   "modes": ["rule", "mlp", "tcn"],
                                   "default": "rule"})
        if path == "/api/schema":
            p = os.path.join(BASE, "feature_schema.json")
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    return self.send_json(json.load(f))
            return self.send_json({"error": "feature_schema.json 不存在，请运行 python -m dl.build_feature_schema"}, 404)
        if path == "/api/experiments":
            p = os.path.join(ACC_DIR, "experiments_archive.json")
            if not os.path.isfile(p):
                return self.send_json({"error": "experiments_archive.json 不存在，"
                                                "请运行 python -m dl.build_experiments_archive"}, 404)
            with open(p, encoding="utf-8") as f:
                return self.send_json(json.load(f))
        if path.startswith("/api/"):
            return self.send_json({"error": "not found"}, 404)
        return self.serve_file(path)

    # --- POST ---
    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/upload":
            return self.api_upload()
        if path == "/api/process":
            body = self.read_json()
            if body is None:
                return self.send_json({"error": "无效的 Content-Length"}, 400)
            name = pipeline.safe_name(body.get("name") or body.get("file") or "")
            src = os.path.join(VIDEOS, name + ".mp4")
            if not os.path.isfile(src):
                return self.send_json({"error": "文件不存在: " + name}, 404)
            models = _pick_models(body.get("models"))
            bad = [m for m in models if not REG.REGISTRY.check(m)["available"]]
            if bad:
                return self.send_json({"error": "模型不可用: %s" % ", ".join(bad),
                                       "detail": {m: REG.REGISTRY.check(m)["reason"]
                                                  for m in bad}}, 409)
            jid = new_job(name, src, models=models)
            return self.send_json({"ok": True, "job": jid, "name": name, "models": models})
        if path == "/api/infer":
            body = self.read_json()
            if body is None:
                return self.send_json({"error": "无效的 Content-Length"}, 400)
            name = pipeline.safe_name(body.get("name") or "")
            model = (body.get("model") or "").lower()
            src = os.path.join(VIDEOS, name + ".mp4")
            if not os.path.isfile(src):
                return self.send_json({"error": "文件不存在: " + name}, 404)
            st = REG.REGISTRY.check(model)
            if not st["available"]:
                return self.send_json({"error": "模型 %s 不可用" % model,
                                       "state": st["state"], "reason": st["reason"]}, 409)
            jid = new_job(name, src, kind="infer", models=(model,))
            return self.send_json({"ok": True, "job": jid, "name": name, "model": model})
        if path == "/api/scan":
            body = self.read_json()
            if body is None:
                return self.send_json({"error": "无效的 Content-Length"}, 400)
            models = _pick_models(body.get("models"))
            pending = []
            for fn in sorted(os.listdir(VIDEOS)):
                if not fn.lower().endswith(".mp4") or fn.startswith("_"):
                    continue
                nm = fn[:-4]
                if not os.path.exists(os.path.join(DEMODIR, nm + ".json")):
                    pending.append(nm)
            jids = [new_job(n, os.path.join(VIDEOS, n + ".mp4"), models=models)
                    for n in pending]
            return self.send_json({"ok": True, "queued": len(jids),
                                   "names": pending, "job": jids[0] if jids else None})
        if path == "/api/delete":
            body = self.read_json()
            if body is None:
                return self.send_json({"error": "无效的 Content-Length"}, 400)
            name = pipeline.safe_name(body.get("name") or "")
            if not name:
                return self.send_json({"error": "缺少名称"}, 400)
            removed = delete_video(name)
            return self.send_json({"ok": True, "removed": removed})
        return self.send_json({"error": "not found"}, 404)

    def api_upload(self):
        n = self._parse_content_length()
        if n is None:
            return self.send_json({"error": "无效的 Content-Length"}, 400)
        if n <= 0:
            return self.send_json({"error": "空文件"}, 400)
        if n > MAX_UPLOAD:
            return self.send_json({"error": "文件过大（%.1f MB），上限 %d MB"
                                            % (n / 1048576, MAX_UPLOAD // 1048576)}, 413)
        raw = self.headers.get("X-Filename") or "video.mp4"
        fn = urllib.parse.unquote(raw)
        ext = os.path.splitext(fn)[1].lower()
        if ext not in ALLOWED_EXT:
            return self.send_json({"error": "不支持的格式 %s（允许 %s）"
                                            % (ext or "无扩展名",
                                               ", ".join(sorted(ALLOWED_EXT)))}, 415)
        name = pipeline.unique_name(pipeline.safe_name(fn))
        dest = os.path.join(VIDEOS, name + ".mp4")
        tmp = dest + ".part"
        got = 0
        t0 = time.time()
        try:
            with open(tmp, "wb") as f:
                while got < n:
                    chunk = self.rfile.read(min(1 << 20, n - got))
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
            if got != n:
                raise IOError("上传不完整 %d/%d" % (got, n))

            # 解码校验：不是能打开的视频就当失败，避免坏文件卡住后续处理
            try:
                info = pipeline.probe(tmp)
                if not info["w"] or not info["h"]:
                    raise ValueError("无有效视频流")
            except Exception as e:
                raise IOError("视频校验失败: %s" % e)

            os.replace(tmp, dest)
        except Exception as e:
            for p in (tmp, dest):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            return self.send_json({"error": str(e)}, 400)

        size_mb = got / 1048576
        rate = size_mb / max(time.time() - t0, 1e-3)
        print(f"[UPLOAD] {name}.mp4  {size_mb:.1f}MB  {rate:.1f}MB/s")
        models = _pick_models(self.headers.get("X-Models"))
        jid = new_job(name, dest, models=models)
        return self.send_json({"ok": True, "job": jid, "name": name,
                               "size": got, "seconds": round(time.time() - t0, 1),
                               "models": models})

    # --- 静态文件（白名单 + Range，视频可任意拖动） ---
    STATIC_ALLOW_DIRS = ("assets", "videos", "output", "acceptance")

    def serve_file(self, path):
        rel = urllib.parse.unquote(path.lstrip("/")) or "demo.html"
        if rel == "":
            rel = "demo.html"
        norm_rel = rel.replace("\\", "/").lstrip("/")
        parts = [p for p in norm_rel.split("/") if p]
        # 静态白名单：仅允许 demo.html 以及 assets/、videos/、output/、acceptance/，
        # 拒绝任何隐藏文件/目录（以 '.' 开头）以及 .py 源码
        if not parts or any(p.startswith(".") for p in parts) or norm_rel.lower().endswith(".py"):
            return self.send_json({"error": "forbidden"}, 403)
        if norm_rel != "demo.html" and parts[0] not in self.STATIC_ALLOW_DIRS:
            return self.send_json({"error": "forbidden"}, 403)
        full = safe_join(norm_rel)
        if full is None:
            return self.send_json({"error": "forbidden"}, 403)
        if os.path.isdir(full):
            return self.send_json({"error": "forbidden"}, 403)
        if not os.path.isfile(full):
            return self.send_json({"error": "not found: " + rel}, 404)

        size = os.path.getsize(full)
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"

        start, end = 0, size - 1
        code = 200
        rng = self.headers.get("Range") or ""
        m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
        if m and size > 0:
            a, b = m.group(1), m.group(2)
            if a:
                start = int(a)
                end = int(b) if b else size - 1
            elif b:                                   # 后缀范围: bytes=-N
                start = max(0, size - int(b))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            code = 206

        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        with open(full, "rb") as f:
            f.seek(start)
            remain = end - start + 1
            while remain > 0:
                chunk = f.read(min(1 << 20, remain))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remain -= len(chunk)

    def log_message(self, fmt, *args):
        msg = fmt % args
        if any(k in msg for k in (" 404 ", " 403 ", " 500 ", " 416 ")):
            sys.stderr.write(f"  {msg}\n")


class FallServer(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = FallServer(("127.0.0.1", port), Handler)
    print("=" * 58)
    print("  跌倒检测演示台")
    print(f"  打开: http://127.0.0.1:{port}/demo.html")
    print(f"  视频: {len(list_videos())} 个已入库")
    print("  Ctrl+C 停止")
    print("=" * 58)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
