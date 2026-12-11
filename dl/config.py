# -*- coding: utf-8 -*-
"""路径与常量配置。所有路径可用环境变量覆盖，便于换机器复现。

**仓库里不写死任何个人绝对路径**：默认值按「环境变量 → 包内 data/ → 家目录常见位置」
顺序解析，换机器只需设 FALL_URFD 即可。
"""
import os

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 项目根（含 dl/ 的那层）


def _first_dir(*cands):
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return cands[-1] if cands else ""


def _first_file(*cands):
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return cands[-1] if cands else ""


# URFD 根目录：缓存、原始标注、特征表源都在这里
# 优先级：环境变量 → 包内 data/urfd → 家目录下常见的实验位置
URFD = _first_dir(
    os.environ.get("FALL_URFD"),
    os.path.join(PKG, "data", "urfd"),
    os.path.expanduser(os.path.join("~", "Desktop", "fall_datasets", "urfd")),
)
KP_DIR = os.path.join(URFD, "cache", "kp")
RAW_DIR = os.path.join(URFD, "raw")

# 官方标注（逐帧 -1/0/1）
FALL_CSV = os.path.join(RAW_DIR, "urfall-cam0-falls.csv")
ADL_CSV = os.path.join(RAW_DIR, "urfall-cam0-adls.csv")

# 折号表：只需「序列名 + 折号」两列（data/folds.csv，70 行），
# 不再依赖 22 MB 的逐帧特征表；设 FALL_FRAMES_CSV 可指回原大表
FRAMES_CSV = _first_file(
    os.environ.get("FALL_FRAMES_CSV"),
    os.path.join(PKG, "data", "folds.csv"),
)

OUT_DIR = os.environ.get("FALL_DL_OUT") or os.path.join(URFD, "dl_out")

# 标签编码
LABEL_NORMAL, LABEL_TRANSITION, LABEL_LYING = -1, 0, 1
LABEL_UNANNOTATED = -2          # 原始标注缺行
CLASS_NAMES = ("normal", "fall", "intentional_lying")
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}

# MediaPipe Pose 33 点索引（用于取髋/肩，勿改顺序）
NOSE, L_SHO, R_SHO = 0, 11, 12
L_HIP, R_HIP = 23, 24
L_KNE, R_KNE = 25, 26
L_ANK, R_ANK = 27, 28

VIS_OK = 0.3        # 与 dump_kp.py 的可见度阈值保持一致
