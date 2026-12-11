# -*- coding: utf-8 -*-
"""
分屏演示视频生成器（通用版）
  左: 原始视频（等比适配，不足补黑边）
  右: MediaPipe 骨架(带可信度判定) + B路前景框 + 运动热力图 + 顶部特征条 + 右侧宽高比标尺
输入可以是任意分辨率 / 任意帧率 / 任意编码的视频（由 pipeline.py 先归一化）
输出: H.264 (浏览器可直接播放)
用法: python make_sidebyside.py videos/1.mp4 videos/2.mp4
"""
import sys, os, json, subprocess
import numpy as np
import cv2
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont
import fall_detect as fd

BASE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(BASE, "output")
DEMODIR = os.path.join(OUTDIR, "demo")

MP_POSE = mp.solutions.pose

SIDE_W, SIDE_H = 640, 480
BAR_H = 46
TOP_H = 78
def _find_cjk_font():
    """跨平台找一个能画中文的字体；找不到返回 None（退化为 PIL 默认字体，中文会变方框）。"""
    cands = [
        "C:/Windows/Fonts/msyh.ttc",          # Windows 微软雅黑
        "C:/Windows/Fonts/simhei.ttf",        # Windows 黑体
        "/System/Library/Fonts/PingFang.ttc",  # macOS 苹方
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


FONT_PATH = _find_cjk_font()
try:
    f_title = ImageFont.truetype(FONT_PATH, 22)
    f_big = ImageFont.truetype(FONT_PATH, 24)
    f_body = ImageFont.truetype(FONT_PATH, 17)
    f_small = ImageFont.truetype(FONT_PATH, 13)
except (OSError, TypeError):                       # 无 CJK 字体时兜底
    f_title = f_big = f_body = f_small = ImageFont.load_default()

STATE_CN = {"静止": "静止", "站立/行走": "站立", "下坠": "下坠", "倾斜": "倾斜",
            "倒地": "倒地", "动作爆发": "动作", "无目标": "未锁定"}

C_SKEL_LINE = (255, 150, 30)
C_SKEL_DOT = (240, 240, 240)
C_WEAK_LINE = (128, 130, 138)
C_WEAK_DOT = (150, 152, 160)
C_JOINT = (0, 215, 255)
C_BOX = (0, 255, 255)
C_ALERT = (60, 60, 235)
C_PANEL = (14, 16, 22)


def build_header():
    img = Image.new("RGB", (SIDE_W * 2, BAR_H), (24, 26, 32))
    d = ImageDraw.Draw(img)
    d.text((SIDE_W // 2, BAR_H // 2), "原始画面", font=f_title, fill=(232, 233, 238), anchor="mm")
    d.text((SIDE_W + SIDE_W // 2, BAR_H // 2), "骨骼关键点 · 特征提取",
           font=f_title, fill=(255, 205, 90), anchor="mm")
    d.line([(SIDE_W, 0), (SIDE_W, BAR_H)], fill=(72, 76, 88), width=1)
    tw = d.textlength("骨骼关键点 · 特征提取", font=f_title)
    cx = SIDE_W + SIDE_W // 2
    d.line([(cx - tw / 2, BAR_H - 7), (cx + tw / 2, BAR_H - 7)], fill=(255, 205, 90), width=2)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def fit_frame(frame):
    """把任意尺寸画面等比装进 640x480 画布，返回 (画布, 缩放比, x偏移, y偏移)。"""
    h, w = frame.shape[:2]
    s = min(SIDE_W / w, SIDE_H / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    canvas = np.zeros((SIDE_H, SIDE_W, 3), np.uint8)
    ox, oy = (SIDE_W - nw) // 2, (SIDE_H - nh) // 2
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=interp)
    return canvas, s, ox, oy


def asp_y(v, y0, y1):
    return int(y1 - min(max(v, 0.0), 3.0) / 3.0 * (y1 - y0))


CORE_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


def skel_asp(lm):
    xs = [l.x for l in lm if l.visibility > 0.3]
    ys = [l.y for l in lm if l.visibility > 0.3]
    if len(xs) < 6:
        return None
    return (max(xs) - min(xs)) / max(max(ys) - min(ys), 1e-6)


def draw_motion_heat(right, gray, prev_gray):
    """帧差运动区域热力图: 骨架缺席时也能看到'哪里在动'"""
    if prev_gray is None:
        return
    diff = cv2.absdiff(gray, prev_gray)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    mask = (diff > 16).astype(np.uint8)
    if mask.sum() < 40:
        return
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    heat = cv2.applyColorMap(np.clip(diff.astype(np.int16) * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_HOT)
    m3 = cv2.merge([mask * 255] * 3).astype(bool)
    right[m3] = cv2.addWeighted(heat, 0.42, right, 0.58, 0)[m3]


def draw_skeleton(right, res, asp_b):
    """返回 (是否有骨架, 是否可信, 骨架asp)"""
    if not res.pose_landmarks:
        return False, False, None
    lm = res.pose_landmarks.landmark
    a = skel_asp(lm)
    trusted = True
    if a is not None and asp_b is not None and asp_b > 1.20 and a < 1.00 and (asp_b - a) > 0.40:
        trusted = False                       # 前景说躺倒、骨架说站立 -> 姿态幻觉
    line_col = C_SKEL_LINE if trusted else C_WEAK_LINE
    dot_col = C_SKEL_DOT if trusted else C_WEAK_DOT
    for i, j in CORE_CONNECTIONS:
        p1 = (int(lm[i].x * SIDE_W), int(lm[i].y * SIDE_H))
        p2 = (int(lm[j].x * SIDE_W), int(lm[j].y * SIDE_H))
        cv2.line(right, p1, p2, line_col, 2 if trusted else 1, cv2.LINE_AA)
    for k in range(11, 29):
        cv2.circle(right, (int(lm[k].x * SIDE_W), int(lm[k].y * SIDE_H)),
                   2, dot_col, -1, cv2.LINE_AA)
    if trusted:
        for i in (11, 12, 23, 24):
            cv2.circle(right, (int(lm[i].x * SIDE_W), int(lm[i].y * SIDE_H)), 6, C_JOINT, -1, cv2.LINE_AA)
        hx = int((lm[23].x + lm[24].x) / 2 * SIDE_W)
        hy = int((lm[23].y + lm[24].y) / 2 * SIDE_H)
        cv2.circle(right, (hx, hy), 11, C_JOINT, 2, cv2.LINE_AA)
    return True, trusted, a


def draw_box(right, row_b, s=1.0, ox=0, oy=0):
    """前景框：原始像素坐标 -> 画布坐标（含等比缩放与黑边偏移）"""
    if row_b and row_b.get("box"):
        x, y, bw, bh = row_b["box"]
        x = int(x * s) + ox
        y = int(y * s) + oy
        bw = max(4, int(bw * s))
        bh = max(4, int(bh * s))
        cv2.rectangle(right, (x, y), (x + bw, y + bh), C_BOX, 2, cv2.LINE_AA)
        for cx, cy in ((x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)):
            cv2.line(right, (cx - 6, cy), (cx + 6, cy), C_BOX, 2, cv2.LINE_AA)
            cv2.line(right, (cx, cy - 6), (cx, cy + 6), C_BOX, 2, cv2.LINE_AA)


def top_panel(right, tf, state_cn, route, weak):
    img = Image.fromarray(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, SIDE_W, TOP_H], fill=(12, 14, 20, 178))
    d.line([(0, TOP_H), (SIDE_W, TOP_H)], fill=(70, 74, 86, 160), width=1)

    col = (255, 110, 110) if "跌倒" in state_cn else (255, 205, 90)
    d.text((16, 24), state_cn, font=f_big, fill=col, anchor="lm")
    d.text((16, 56), "生效路线 " + route, font=f_small, fill=(155, 160, 175), anchor="lm")

    asp = tf.get("asp"); hip = tf.get("hip"); ang = tf.get("ang"); en = tf.get("energy")
    items = [("宽高比", "--" if asp is None else "%.2f" % asp,
              (255, 110, 110) if (asp or 0) > 1.25 else (150, 240, 190)),
             ("髋部高", "--" if hip is None else "%.3f" % hip, (215, 225, 240)),
             ("躯干角", "--" if ang is None else "%.1f°" % ang, (215, 225, 240)),
             ("帧差能", "--" if en is None else "%.2f" % en, (215, 225, 240))]
    x = 150
    for k, v, c in items:
        d.text((x, 22), k, font=f_small, fill=(150, 156, 170), anchor="lm")
        d.text((x, 48), v, font=f_body, fill=c, anchor="lm")
        x += 108

    if weak:
        tw = d.textlength("姿态不可信", font=f_small)
        d.rounded_rectangle([SIDE_W - tw - 30, 8, SIDE_W - 10, 8 + 22], radius=4,
                            fill=(120, 40, 40, 210))
        d.text((SIDE_W - 20, 19), "姿态不可信", font=f_small, fill=(255, 200, 200), anchor="rm")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def draw_ruler(right, asp_val):
    bx0, bx1, by0, by1 = 606, 632, 96, 442
    ov = right.copy()
    cv2.rectangle(ov, (bx0 - 4, by0 - 26), (bx1 + 4, by1 + 8), C_PANEL, -1)
    right[:] = cv2.addWeighted(ov, 0.80, right, 0.20, 0)
    cv2.rectangle(right, (bx0, by0), (bx1, by1), (95, 99, 110), 1)
    ty = asp_y(1.25, by0, by1)
    cv2.line(right, (bx0 - 4, ty), (bx1 + 4, ty), C_ALERT, 2)
    if asp_val is not None and asp_val == asp_val:
        cy = asp_y(asp_val, by0, by1)
        col = C_ALERT if asp_val > 1.25 else (110, 240, 160)
        cv2.rectangle(right, (bx0 + 1, cy - 4), (bx1 - 1, cy + 4), col, -1)
    return bx0, bx1, ty


def draw_ruler_labels(right, ruler):
    bx0, bx1, ty = ruler
    img = Image.fromarray(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    cx = (bx0 + bx1) // 2

    def t(y, s, c, dx=0):
        d.text((cx + dx, y), s, font=f_small, fill=c, anchor="mm",
               stroke_width=2, stroke_fill=(10, 12, 18))
    t(88, "3.0", (190, 195, 205), -2)
    t(452, "0", (190, 195, 205), -2)
    t(ty, "1.25", (255, 122, 122), -22)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def caption(canvas, left_txt, right_txt):
    """画面底部文字：用 PIL 绘制，支持中文文件名与任意宽高比。"""
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    d.text((12, BAR_H + SIDE_H - 16), left_txt, font=f_body, fill=(240, 240, 245),
           anchor="lm", stroke_width=2, stroke_fill=(10, 12, 18))
    d.text((SIDE_W + SIDE_W - 12, BAR_H + SIDE_H - 16), right_txt, font=f_body,
           fill=(240, 240, 245), anchor="rm", stroke_width=2, stroke_fill=(10, 12, 18))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def process(video, out, demo_json=None, cb=None):
    """合成单个视频的分屏演示片。cb(frac) 回报 0~1 进度。"""
    name = os.path.splitext(os.path.basename(video))[0]
    demo_json = demo_json or os.path.join(DEMODIR, f"{name}.json")
    if not os.path.exists(demo_json):
        raise FileNotFoundError(f"缺少特征数据 {demo_json}，请先运行 demo_export.py")
    with open(demo_json, encoding="utf-8") as f:
        demo = json.load(f)
    trace, events = demo["trace"], demo["events"]
    route = events[0]["route"] if events else "-"
    ev_t = [round(e["t"], 2) for e in events]

    rows_b, _, _ = fd.run_route_b(video)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    tmp = os.path.join(OUTDIR, f"_{name}_raw.avi")
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), fps, (SIDE_W * 2, BAR_H + SIDE_H))
    if not writer.isOpened():
        raise RuntimeError("无法创建临时视频写入器")
    header = build_header()

    pose = MP_POSE.Pose(static_image_mode=False, model_complexity=1,
                        min_detection_confidence=0.3, min_tracking_confidence=0.3)
    ps = fd.pose_scale_for(SIDE_W, SIDE_H)
    idx, weak_cnt, has_cnt = 0, 0, 0
    prev_gray = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame, s, ox, oy = fit_frame(frame)
        right = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        draw_motion_heat(right, gray, prev_gray)
        prev_gray = gray
        big = cv2.resize(frame, None, fx=ps, fy=ps)
        res = pose.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))

        row_b = rows_b[idx] if idx < len(rows_b) else None
        asp_b = row_b["aspect"] if (row_b and row_b.get("ok")) else None
        has, trusted, _ = draw_skeleton(right, res, asp_b)
        has_cnt += int(has); weak_cnt += int(has and not trusted)
        draw_box(right, row_b, s, ox, oy)

        tf = trace[idx] if idx < len(trace) else {}
        t = idx / fps
        state_cn = STATE_CN.get(tf.get("state", ""), tf.get("state", "-"))
        if any(0 <= t - et <= 0.50 for et in ev_t):
            state_cn = "跌倒!"
        ruler = draw_ruler(right, tf.get("asp"))
        right = top_panel(right, tf, state_cn, route, has and not trusted)
        right = draw_ruler_labels(right, ruler)

        canvas = np.zeros((BAR_H + SIDE_H, SIDE_W * 2, 3), np.uint8)
        canvas[:BAR_H] = header
        canvas[BAR_H:, :SIDE_W] = frame
        canvas[BAR_H:, SIDE_W:] = right
        canvas = caption(canvas, os.path.basename(video), f"t = {t:05.2f}s")
        writer.write(canvas)
        idx += 1
        if cb and total and idx % 3 == 0:
            cb(min(1.0, idx / total))
    pose.close(); cap.release(); writer.release()

    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-c:v", "libx264",
                    "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", out], check=True)
    os.remove(tmp)
    print(f"[OK] {out}  {idx} 帧 / {idx/fps:.2f}s  骨架帧 {has_cnt}  其中不可信 {weak_cnt}")
    if cb:
        cb(1.0)
    return {"frames": idx, "fps": round(fps, 2), "skel_frames": has_cnt, "weak_frames": weak_cnt}


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    for p in sys.argv[1:]:
        n = os.path.splitext(os.path.basename(p))[0]
        process(p, os.path.join(OUTDIR, f"{n}_sidebyside.mp4"))
