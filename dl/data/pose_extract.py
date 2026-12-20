# -*- coding: utf-8 -*-
"""从任意视频抽 33 关键点，产出与 `cache/kp` 同构的 `Sequence`。

**参数必须与训练侧完全一致**，否则跨机位比较无效：
    - MediaPipe Pose: static_image_mode=False, model_complexity=1,
      min_detection_confidence=0.3, min_tracking_confidence=0.3
      （与 urfd/dump_kp.py 相同）
    - 推理前按 fall_detect.pose_scale_for(W, H) 放大（小目标补偿）
    - frame_ok 语义与 pose_source.load_sequence 一致：该帧存在有限坐标即为 True

注意：`dl/predict.py` 里旧的 `read_video_kp` 用的是 conf=0.5 且未放大，
与训练不一致，仅供手动试跑；跨机位实验一律走本模块。
"""
import json
import os
import uuid

import cv2
import numpy as np

from .. import config as C
from . import pose_source


def _pose_conf():
    return dict(static_image_mode=False, model_complexity=1,
                min_detection_confidence=0.3, min_tracking_confidence=0.3)


def _load_fresh_cache(video_path, cache_json):
    """单次读取并校验关键点缓存（mtime + 可选 source_size）；过期或损坏返回 None。"""
    if not (cache_json and os.path.exists(cache_json)):
        return None
    try:
        v_st = os.stat(video_path)
        c_st = os.stat(cache_json)
        if c_st.st_mtime_ns < v_st.st_mtime_ns:
            return None
        with open(cache_json, encoding="utf-8") as f:
            d = json.load(f)
        src_sz = d.get("source_size")
        if src_sz is not None and int(src_sz) != v_st.st_size:
            return None
        return _build(d.get("name") or os.path.basename(cache_json), d["fps"],
                      d.get("w", 0), d.get("h", 0), d["kp"])
    except Exception:
        return None


def extract(video_path, name=None, cache_json=None):
    """抽关键点并返回 Sequence（labels 全 -2，fold=-1，seq_class='test'）。"""
    cached = _load_fresh_cache(video_path, cache_json)
    if cached is not None:
        return cached

    import mediapipe as mp                      # 延迟导入，纯数据脚本不强依赖
    from .. import config as _C                # noqa: F401  (保持导入顺序稳定)
    import fall_detect as fd                    # 只用它的 pose_scale_for，保证同参

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("打不开视频: %s" % video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = fd.pose_scale_for(W, H)

    pose = mp.solutions.pose.Pose(**_pose_conf())
    frames, kps = 0, []
    while True:
        good, frame = cap.read()
        if not good:
            break
        frames += 1
        big = cv2.resize(frame, None, fx=s, fy=s) if s > 1 else frame
        res = pose.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks:
            kps.append(None)
            continue
        kps.append([{"x": round(float(p.x), 5), "y": round(float(p.y), 5),
                     "v": round(float(p.visibility), 4)}
                    for p in res.pose_landmarks.landmark])
    cap.release()
    pose.close()

    if cache_json:
        os.makedirs(os.path.dirname(cache_json), exist_ok=True)
        try:
            src_size = os.path.getsize(video_path)
        except OSError:
            src_size = None
        tmp = cache_json + ".%s.tmp" % uuid.uuid4().hex[:8]
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"name": name or os.path.basename(video_path), "fps": fps,
                           "w": W, "h": H, "n": len(kps), "source_size": src_size,
                           "kp": kps},
                          f, separators=(",", ":"))
            os.replace(tmp, cache_json)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return _build(name or os.path.basename(video_path), fps, W, H, kps)


def _build(name, fps, w, h, kps):
    n = len(kps)
    kp = np.full((n, 33, 2), np.nan, dtype=np.float32)
    vis = np.zeros((n, 33), dtype=np.float32)
    for i, frame in enumerate(kps):
        if not frame:
            continue
        for j, p in enumerate(frame):
            vis[i, j] = float(p.get("v", 0.0))
            if np.isfinite(p.get("x", np.nan)) and np.isfinite(p.get("y", np.nan)):
                kp[i, j, 0] = float(p["x"])
                kp[i, j, 1] = float(p["y"])
    # 与 pose_source.load_sequence 完全一致的 frame_ok 语义
    ok = np.isfinite(kp[:, :, 0]).any(axis=1)
    return pose_source.Sequence(
        name=name, fps=float(fps), width=int(w), height=int(h),
        kp=kp, vis=vis, frame_ok=ok,
        labels=np.full(n, C.LABEL_UNANNOTATED, dtype=np.int8),
        seq_class="test", fold=-1)


def _from_json(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return _build(d.get("name") or os.path.basename(path), d["fps"],
                  d.get("w", 0), d.get("h", 0), d["kp"])
