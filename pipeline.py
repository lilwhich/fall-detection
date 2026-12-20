# -*- coding: utf-8 -*-
"""
通用跌倒检测管线
    任意视频 -> 编码归一化(H.264/≤1280) -> 双路特征提取 -> 动作时间轴
    -> 骨骼特征视图 + 分屏视频 ->（可选）深度模型推理

对外只有一个入口:
    process(path, cb, dl_models=()) -> meta dict
cb(frac, stage) 用于向上层回报 0~1 的总进度。

规则系统始终运行（骨架叠加、时间轴、事件日志都由它产出）；
dl_models 里指定的深度模型并列跑一遍，结果写进 demo JSON 的 `dl` 字段。

命令行:
    python pipeline.py videos/1.mp4 [更多视频...]
    python pipeline.py --dl tcn videos/1.mp4
"""
import os, re, sys, json, time, subprocess

BASE = os.path.dirname(os.path.abspath(__file__))
VIDEOS = os.path.join(BASE, "videos")
OUTPUT = os.path.join(BASE, "output")
DEMODIR = os.path.join(OUTPUT, "demo")

for _d in (VIDEOS, OUTPUT, DEMODIR):
    os.makedirs(_d, exist_ok=True)

MAX_SIDE = 1280          # 长边上限: 兼顾清晰度与 CPU 推理速度
MAX_FPS = 60.0


# ---------------------------------------------------------------- 工具
def safe_name(filename):
    """把任意文件名清洗成可用作路径与 URL 的名字（保留中文/字母/数字/-/_）。"""
    base = os.path.basename(str(filename).replace("\\", "/"))
    base = os.path.splitext(base)[0]
    base = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", base, flags=re.UNICODE)
    base = re.sub(r"_+", "_", base).strip("_")
    return base[:60] or "video"


def unique_name(name):
    """若 videos/ 下已有同名文件，追加时间戳避免覆盖。"""
    if not os.path.exists(os.path.join(VIDEOS, name + ".mp4")):
        return name
    return f"{name}_{time.strftime('%H%M%S')}"


def run_capture(cmd, timeout=None):
    """跑子进程并拿到输出。

    为什么不用 `capture_output=True`：在长时间运行的服务里，管道捕获会静默失效
    （rc=0、stdout 读到空串；Windows + 多线程 HTTP 服务实测复现），
    表现为「ffprobe 读不到任何东西 → 上传被误判为文件损坏」。
    改用临时文件接收输出，绕开管道这一环。返回 (rc, stdout, stderr)。
    """
    import tempfile
    with tempfile.TemporaryDirectory(prefix="fd_cap_") as td:
        op = os.path.join(td, "out.txt")
        ep = os.path.join(td, "err.txt")
        with open(op, "wb") as fo, open(ep, "wb") as fe:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                               timeout=timeout)
        with open(op, "rb") as fo, open(ep, "rb") as fe:
            out = fo.read().decode("utf-8", "replace")
            err = fe.read().decode("utf-8", "replace")
    return r.returncode, out, err


def probe(path):
    try:
        rc, out, err = run_capture(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height,r_frame_rate,pix_fmt,nb_frames"
                              ":format=duration,size",
             "-of", "json", path])
    except FileNotFoundError:
        # 环境问题不要伪装成「文件损坏」：ffprobe 缺失时上传会被误判为不能解码
        raise RuntimeError("未找到 ffprobe（FFmpeg 未安装或不在 PATH 中）")
    j = json.loads(out or "{}")
    st = (j.get("streams") or [{}])[0]
    fmt = j.get("format") or {}
    if rc != 0 and not st.get("width"):
        raise RuntimeError("ffprobe 读取失败：%s"
                           % ((err or "").strip()[:160] or "无输出（文件不存在或损坏）"))
    try:
        num, den = (st.get("r_frame_rate") or "25/1").split("/")
        fps = float(num) / float(den or 1)
    except Exception:
        fps = 25.0
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    return {
        "codec": st.get("codec_name") or "?",
        "w": int(st.get("width") or 0),
        "h": int(st.get("height") or 0),
        "fps": round(min(fps, MAX_FPS), 3),
        "raw_fps": round(fps, 3),
        "pix_fmt": st.get("pix_fmt") or "?",
        "frames": int(st.get("nb_frames") or 0),
        "duration": round(float(fmt.get("duration") or 0), 3),
        "size": int(fmt.get("size") or 0),
    }


def normalize(path, cb=None):
    """统一成 H.264 + yuv420p + 长边≤1280，浏览器可直接播放，也控制推理耗时。"""
    info = probe(path)
    w, h = info["w"], info["h"]
    scale = MAX_SIDE / max(w, h) if max(w, h) > MAX_SIDE else 1.0
    need_codec = info["codec"] != "h264" or info["pix_fmt"] not in ("yuv420p", "yuvj420p")
    need_fps = info["raw_fps"] > MAX_FPS
    if not need_codec and scale >= 1.0 and not need_fps:
        return path, info, False

    if cb:
        cb(0.04, "转码归一化")
    tmp = os.path.join(VIDEOS, f"_{os.path.basename(path)}.norm.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", path]
    vf = []
    if scale < 1.0:
        if w >= h:
            vf.append(f"scale={int(round(w * scale / 2) * 2)}:-2")
        else:
            vf.append(f"scale=-2:{int(round(h * scale / 2) * 2)}")
    if need_fps:
        vf.append(f"fps={MAX_FPS:g}")
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    os.replace(tmp, path)
    return path, probe(path), True


def grab_poster(video, out, at=0.05):
    """抽一帧当封面，避免页面首帧还没解码时出现黑块。"""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{at}", "-i", video,
                    "-frames:v", "1", "-q:v", "3", out],
                   check=True, stdin=subprocess.DEVNULL)


def make_feature_clip(sbs_path, out_path, cb=None):
    """从 1280x526 的分屏片里裁出右半（纯特征视图），供演示台下方放大展示。"""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", sbs_path,
                    "-vf", "crop=640:526:640:0", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    out_path], check=True, stdin=subprocess.DEVNULL)
    if cb:
        cb(1.0)


# ---------------------------------------------------------------- 主流程
def run_dl(path, models, cb=None):
    """对同一段视频跑深度模型推理。关键点只抽一次（后续模型复用缓存）。

    这里做的是**整段视频离线分析**：先抽完全部帧的关键点，再按因果窗口滑窗推理。
    不是摄像头实时流式处理，对外不要这么宣传。
    """
    import dl.infer as DI

    # 关键点缓存放在 output/_kpcache（已被 .gitignore 覆盖），
    # **不能**写进数据集的 cache/kp：那里是 pose_source 枚举序列的目录，
    # 多一个文件就会让 load_all() 把它当成第 71 段视频。
    kp_cache = os.path.join(OUTPUT, "_kpcache",
                            os.path.splitext(os.path.basename(path))[0] + ".json")
    out = {}
    for i, m in enumerate(models):
        if cb:
            cb(0.60 + 0.30 * i / max(1, len(models)), "深度推理（%s）" % m.upper())
        try:
            r = DI.infer_video(path, model=m, kp_cache=kp_cache)
            out[m] = r
        except Exception as e:                       # 单模型失败不影响另一个
            out[m] = {"model": m, "error": "%s: %s" % (type(e).__name__, e),
                      "n_windows": 0, "probs": [], "events": []}
    return out


def process(path, cb=None, dl_models=()):
    """处理单个视频。cb(frac, stage) 回报进度；返回元数据。

    dl_models: 需要额外跑的深度模型，如 ("mlp", "tcn")。规则系统始终运行，
    因为骨架叠加、时间轴、事件日志都由它产出；深度模型结果并列写入 demo JSON。
    """
    import demo_export
    import make_sidebyside as sbs

    def step(f, s):
        if cb:
            cb(max(0.0, min(1.0, f)), s)

    t0 = time.time()
    name = os.path.splitext(os.path.basename(path))[0]
    step(0.01, "读取视频信息")
    info = probe(path)
    print(f"[INFO] {name}: {info['w']}x{info['h']} {info['fps']}fps {info['codec']} "
          f"{info['duration']:.2f}s")

    step(0.03, "转码归一化")
    path, info, transcoded = normalize(path, cb)
    if transcoded:
        print(f"[INFO] 已转码为 H.264 {info['w']}x{info['h']}")

    step(0.08, "双路特征提取（姿态 + 背景建模）")
    demo_json = demo_export.run(path, DEMODIR,
                                cb=lambda f: step(0.08 + 0.50 * f, "双路特征提取"))

    step(0.60, "生成动作时间轴")
    with open(demo_json, encoding="utf-8") as f:
        data = json.load(f)

    dl_result = {}
    if dl_models:
        dl_result = run_dl(path, tuple(dl_models), cb=step)

    hybrid_result = None
    if dl_result:
        try:
            from dl import fusion as DF
            hybrid_result = DF.fuse_rule_and_dl(data.get("events") or [], dl_result, min_win_cov=0.50)
        except Exception as e:
            hybrid_result = {"mode": "hybrid", "error": "%s: %s" % (type(e).__name__, e),
                             "events": [], "rejected": [], "fall_count": 0}

    sbs_path = os.path.join(OUTPUT, f"{name}_sidebyside.mp4")
    step(0.90, "合成骨骼特征视图")
    stats = sbs.process(path, sbs_path, demo_json,
                        cb=lambda f: step(0.90 + 0.08 * f, "合成骨骼特征视图"))

    feat_path = os.path.join(OUTPUT, f"{name}_feature.mp4")
    step(0.98, "裁切特征特写")
    make_feature_clip(sbs_path, feat_path)

    poster = os.path.join(OUTPUT, f"{name}_poster.jpg")
    feat_poster = os.path.join(OUTPUT, f"{name}_feature_poster.jpg")
    grab_poster(path, poster)
    grab_poster(feat_path, feat_poster, 0.0)

    # 把展示用路径写回特征数据，前端直接读取即可
    data.update({
        "video": f"videos/{os.path.basename(path)}",
        "sidebyside": f"output/{os.path.basename(sbs_path)}",
        "feature": f"output/{os.path.basename(feat_path)}",
        "poster": f"output/{os.path.basename(poster)}",
        "feature_poster": f"output/{os.path.basename(feat_poster)}",
        "created": round(time.time(), 1),
        "dl": dl_result,
        "hybrid": hybrid_result,
        "meta": {"w": info["w"], "h": info["h"], "fps": info["fps"],
                 "duration": info["duration"], "codec": info["codec"],
                 "transcoded": transcoded, "skel_frames": stats["skel_frames"],
                 "weak_frames": stats["weak_frames"],
                 "dl_models": list(dl_models),
                 "elapsed": round(time.time() - t0, 1)},
    })
    with open(demo_json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    step(1.0, "完成")
    extra = ""
    for m, r in dl_result.items():
        if r.get("error"):
            extra += f" | {m.upper()} 失败"
        else:
            extra += f" | {m.upper()} {len(r.get('events') or [])} 次"
    print(f"[DONE] {name}: 规则 {data['fall_count']} 次{extra}, 耗时 {time.time()-t0:.1f}s")
    return data


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--dl", default="", help="逗号分隔的深度模型，如 tcn 或 mlp,tcn")
    a = ap.parse_args()
    models = tuple(m.strip() for m in a.dl.split(",") if m.strip())
    for p in a.videos:
        process(os.path.abspath(p), dl_models=models,
                cb=lambda f, s: print(f"\r  {s:24s} {f*100:5.1f}%", end=""))
        print()
