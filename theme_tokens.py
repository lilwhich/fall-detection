# -*- coding: utf-8 -*-
"""FallGuard 后端视频叠加与 HUD 绘制色表（仅用于 OpenCV / PIL 渲染）。

注意：本文件不再作为前端网页 UI 的设计令牌真相源。
前端网页可自由决定主题明暗、配色方案、品牌色与 CSS 变量命名，无需与本文件保持同名或同值。

骨架绘制量化规范（基准分辨率 640×480）：
- 关键点半径 SKEL_POINT_RADIUS = 4 px（关键关节 6 px）
- 骨骼连线宽 SKEL_LINE_WIDTH = 2 px（低置信度降为 1 px）
- 标签字号 HUD_FONT_SIZE = 14 px（按实际画面 min(w/640, h/480) 等比缩放，夹取 [0.75, 2.0]）
"""

from __future__ import annotations

# 仅保留给后端 OpenCV / PIL 骨架与 HUD 叠加绘制（前端网页不读取也不受此表约束）
# 注：前端旧 UI 键名暂留作后端向后兼容，确认 Python 侧无引用后可清理
TOKENS_HEX: dict[str, str] = {
    # 以下原界面键仅作后端兼容保留，前端重做可完全忽略
    "fx-bg": "#f3f5f8",
    "fx-surface": "#ffffff",
    "fx-surface-2": "#f8fafc",
    "fx-surface-3": "#f1f5f9",
    "fx-line": "#dce3ec",
    "fx-line-2": "#cbd5e1",
    "fx-line-3": "#94a3b8",
    "fx-ink": "#0f172a",
    "fx-ink-2": "#334155",
    "fx-ink-3": "#475569",
    "fx-ink-4": "#64748b",
    # 品牌色（后端兼容保留）
    "fx-brand": "#206bc4",
    "fx-brand-ink": "#17538f",
    "fx-brand-soft": "#e9f1fb",
    "fx-brand-line": "#c5daf3",
    # 语义状态色（Color Hunt 高对比配色：报警与关键状态对比度 ≥ 7:1）
    "fx-ok": "#14532d",
    "fx-ok-soft": "#f0fdf4",
    "fx-warn": "#78350f",
    "fx-warn-soft": "#fffbeb",
    "fx-suspect": "#7c2d12",
    "fx-suspect-soft": "#fff7ed",
    "fx-fall": "#991b1b",
    "fx-fall-soft": "#fef2f2",
    "fx-fall-line": "#fca5a5",
    "fx-idle": "#475569",
    "fx-idle-soft": "#f1f5f9",
    # 深色监控画布与暗底语义色
    "fx-mon-canvas": "#0a0f16",
    "fx-mon-bar": "#121b26",
    "fx-mon-ctl": "#1b2633",
    "fx-mon-ctl-hi": "#24313f",
    "fx-mon-line": "#334155",
    "fx-mon-ink": "#f1f5f9",
    "fx-mon-ink-2": "#cbd5e1",
    "fx-mon-ink-3": "#94a3b8",
    "fx-mon-ok": "#15803d",
    "fx-mon-idle": "#475569",
    "fx-mon-warn": "#b45309",
    "fx-mon-suspect": "#c2410c",
    "fx-mon-fall": "#991b1b",
    "fx-mon-fall-border": "#fca5a5",
    # 骨架身体部位固定语义色（后端 OpenCV 叠加绘制用）
    "fx-skel-torso": "#e2e8f0",
    "fx-skel-left": "#38bdf8",
    "fx-skel-right": "#fb923c",
    "fx-skel-head": "#c084fc",
    "fx-skel-joint": "#facc15",
    "fx-skel-weak": "#64748b",
    "fx-skel-alert": "#f87171",
    "fx-skel-box": "#22d3ee",
    "fx-skel-ok-bright": "#4ade80",
    "fx-skel-warn-bright": "#fbbf24",
    "fx-skel-outline": "#0a0f16",
}

# 骨架与 HUD 量化几何常量（基准 640×480）
BASE_W = 640
BASE_H = 480
SKEL_POINT_RADIUS = 4
SKEL_JOINT_RADIUS = 6
SKEL_HIP_RING_RADIUS = 11
SKEL_LINE_WIDTH = 2
SKEL_WEAK_LINE_WIDTH = 1
HUD_FONT_SIZE = 14
HUD_TITLE_SIZE = 20
HUD_BIG_SIZE = 22
HUD_BODY_SIZE = 16


def scale_factor(w: int, h: int) -> float:
    """按实际分辨率相对 640×480 的等比缩放系数，夹取在 [0.75, 2.0]。"""
    return max(0.75, min(2.0, min(w / BASE_W, h / BASE_H)))


def hex_to_rgb(name_or_hex: str) -> tuple[int, int, int]:
    """将令牌名或 #RRGGBB 转为 RGB 元组（PIL 使用）。"""
    h = TOKENS_HEX.get(name_or_hex, name_or_hex).lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def hex_to_bgr(name_or_hex: str) -> tuple[int, int, int]:
    """将令牌名或 #RRGGBB 转为 BGR 元组（OpenCV 使用）。"""
    r, g, b = hex_to_rgb(name_or_hex)
    return (b, g, r)


def hex_to_rgba(name_or_hex: str, alpha: int = 255) -> tuple[int, int, int, int]:
    """将令牌名或 #RRGGBB 转为 RGBA 元组（PIL 半透明底板使用）。"""
    r, g, b = hex_to_rgb(name_or_hex)
    return (r, g, b, alpha)
