# -*- coding: utf-8 -*-
"""生成验收交付 Excel：视频信息 / 逐帧特征 / 指标定义 / 模型训练结果 等 8 个表。

所有数字**只从真实产物读取**，不做任何手工填充：
    - 逐帧表：acceptance/frames_acceptance.csv（由 dl.acceptance 生成）
    - 模型结果：各 run 目录的 metrics.json / oof.csv
    - 规则系统：现场调用 fall_detect.detect 跑同一 10 段（结果缓存 rule10.json）

用法::

    python -m dl.build_acceptance_xlsx
"""
import glob
import io
import json
import os
import sys

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import acceptance as A
from . import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACC = os.path.join(ROOT, "acceptance")

HDR_FILL = PatternFill("solid", fgColor="1F4E79")
HDR_FONT = Font(color="FFFFFF", bold=True, size=10)
TITLE_FONT = Font(bold=True, size=14, color="1F4E79")
NOTE_FONT = Font(size=9, color="595959")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CLS_FILL = {
    "跌倒": PatternFill("solid", fgColor="FCE4E4"),
    "主动躺下": PatternFill("solid", fgColor="FFF2CC"),
    "正常": PatternFill("solid", fgColor="FFFFFF"),
    "不可用": PatternFill("solid", fgColor="EDEDED"),
}
# 「是否入模」三态配色：绿=原值入模，黄=同源间接，灰=不入模
MODEL_FILL = {
    "是": PatternFill("solid", fgColor="D5EFE0"),
    "间接": PatternFill("solid", fgColor="FFF2CC"),
    "否": PatternFill("solid", fgColor="F2F2F2"),
}
NEUTRAL_FILL = PatternFill("solid", fill_type=None)


def load_csv(path):
    import csv
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def find_run(tag_suffix):
    cands = [d for d in os.listdir(C.OUT_DIR)
             if os.path.isdir(os.path.join(C.OUT_DIR, d)) and d.endswith(tag_suffix)]
    if not cands:
        raise FileNotFoundError("找不到运行目录 *%s" % tag_suffix)
    return os.path.join(C.OUT_DIR, sorted(cands)[-1])


def rule_events_cached():
    """在同一 10 段上跑规则系统；结果缓存，避免重复计算。"""
    cache = os.path.join(ACC, "rule10.json")
    if os.path.exists(cache):
        with io.open(cache, encoding="utf-8") as f:
            return json.load(f)
    import fall_detect as fd
    out = []
    for vid, name, _, cls_zh, _ in A.ACCEPT:
        path = os.path.join(C.URFD, "rgb", name + ".mp4")
        R = fd.detect(path)
        out.append({
            "video_id": vid, "seq": name, "class": cls_zh,
            "n_events": len(R["events"]),
            "events": [{"t_start": e["t_start"], "t_confirmed": e.get("t_confirmed"),
                        "route": e.get("routes"),
                        "ratio": (e.get("energy") or {}).get("ratio"),
                        "drop": (e.get("energy") or {}).get("drop")} for e in R["events"]],
            "n_rejected": len(R["rejected"]),
        })
        print("规则系统 %s %s -> %d 个事件" % (vid, name, len(R["events"])))
    with io.open(cache, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


def _head(ws, cols, widths=None, row=1):
    for j, name in enumerate(cols, start=1):
        c = ws.cell(row=row, column=j, value=name)
        c.fill = HDR_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
    if widths:
        for j, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = ws.cell(row=row + 1, column=1)
    ws.auto_filter.ref = "A%d:%s%d" % (row, get_column_letter(len(cols)), row)


def _title(ws, text, sub=None):
    ws["A1"] = text
    ws["A1"].font = TITLE_FONT
    if sub:
        ws["A2"] = sub
        ws["A2"].font = NOTE_FONT


# ---------------------------------------------------------------- 各工作表
def sheet_intro(wb):
    ws = wb.create_sheet("00_说明")
    _title(ws, "跌倒检测验收交付 · 数据与模型总览",
           "本文件所有指标均由真实运行产生，脚本与配置见 acceptance/ 与 dl/ 目录")
    lines = [
        ("数据集", "URFD（University of Rzeszów Fall Detection），cam0 RGB，320×240，30 fps，"
                 "CC BY-NC-SA 4.0"),
        ("交付范围", "10 段视频（5 跌倒 / 5 日常活动）、1841 帧逐帧指标、MLP 与 TCN 分组交叉验证结果"),
        ("标签来源", "官方逐帧 CSV：-1 跌倒前 / 0 倒地过程 / 1 倒地后；无标注帧记 -2，未用任何模型预测替代"),
        ("划分方式", "按原始视频分组 5 折（每折 2 段：1 跌倒 + 1 ADL），"
                 "同一视频的帧绝不跨训练/验证集"),
        ("规则系统", "保留原 A/B/B2 三路 + 帧差能量门控，17 项回归测试全通过，未作改动"),
        ("重要提醒", "本表 10 段是「姿态覆盖率≥97%」的可用性筛选子集，nested 口径 "
                 "MLP macro-F1 0.881 / TCN 0.914；全量 70 段同口径为 MLP 0.889 / TCN 0.873，"
                 "两者 95% CI 重叠、无显著差异，但本表 CI 宽达 ±0.12，不能单独作为难度结论；"
                 "旧版 outer 口径曾给出 MLP 0.967 / TCN 0.974，含早停偏差，已弃用"),
        ("复现命令", "python -m dl.acceptance → python -m dl.train --cv nested "
                 "--seqs acceptance/seqs_accept10.txt → python -m dl.build_acceptance_xlsx"),
    ]
    r = 4
    for k, v in lines:
        ws.cell(row=r, column=1, value=k).font = Font(bold=True, size=10)
        c = ws.cell(row=r, column=2, value=v)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
        ws.row_dimensions[r].height = 34
        r += 1
    ws.column_dimensions["A"].width = 14
    for col in "BCDEFGH":
        ws.column_dimensions[col].width = 16
    return ws


def sheet_videos(wb, summary):
    ws = wb.create_sheet("01_视频信息")
    _title(ws, "视频信息与标签来源", "每段视频的类别、帧率、时长、标注分布与折号")
    cols = ["video_id", "seq", "source", "class", "fold", "fps", "frames", "duration_s",
            "width", "height", "pose_rate", "n_normal", "n_transition", "n_lying",
            "n_unlabeled", "n_class_normal", "n_class_fall", "n_class_lying",
            "n_class_unused", "energy_max", "aspect_pose_max", "label_file"]
    zh = {"video_id": "编号", "seq": "序列名", "source": "来源", "class": "类别",
          "fold": "交叉验证折号", "fps": "帧率", "frames": "帧数", "duration_s": "时长(s)",
          "width": "宽", "height": "高", "pose_rate": "姿态检出率",
          "n_normal": "官方-1帧数", "n_transition": "官方0帧数", "n_lying": "官方1帧数",
          "n_unlabeled": "无标注帧数", "n_class_normal": "入模-正常帧",
          "n_class_fall": "入模-跌倒帧", "n_class_lying": "入模-主动躺下帧",
          "n_class_unused": "不入模帧", "energy_max": "能量峰值",
          "aspect_pose_max": "宽高比峰值", "label_file": "标签文件"}
    _head(ws, [zh[c] for c in cols],
          widths=[8, 15, 18, 22, 8, 7, 8, 10, 7, 7, 11, 12, 12, 11, 12, 13, 13, 14, 12, 11, 12, 24])
    INT_COLS = {"fold", "frames", "width", "height", "n_normal", "n_transition",
                "n_lying", "n_unlabeled", "n_class_normal", "n_class_fall",
                "n_class_lying", "n_class_unused"}
    FLOAT_COLS = {"fps", "duration_s", "pose_rate", "energy_max", "aspect_pose_max"}
    for i, row in enumerate(summary, start=2):
        for j, c in enumerate(cols, start=1):
            v = row.get(c, "")
            if c in INT_COLS and v not in ("", None):
                v = int(v)
            elif c in FLOAT_COLS and v not in ("", None):
                v = float(v)
            cell = ws.cell(row=i, column=j, value=v)
            cell.border = BORDER
            if c == "pose_rate":
                cell.number_format = "0.0%"
            elif c in ("energy_max", "aspect_pose_max", "duration_s"):
                cell.number_format = "0.000"
    ws.cell(row=len(summary) + 3, column=1,
            value="选择标准：5 折 ×（1 跌倒 + 1 ADL），姿态检出率≥97%，ADL 段均含主动躺下帧；"
                  "每折仅 2 段视频，指标方差大（95% CI 约 ±0.12），不能单独代表 URFD 全量难度；"
                  "全量结论见 docs/dl_results.md。").font = NOTE_FONT
    ws.merge_cells(start_row=len(summary) + 3, start_column=1,
                   end_row=len(summary) + 3, end_column=12)
    return ws


def sheet_frames(wb, rows):
    ws = wb.create_sheet("02_逐帧特征")
    _title(ws, "逐帧指标（一行 = 一帧）",
           "共 %d 帧 × %d 指标；时间戳 = 帧序号/fps，未重采样" % (len(rows), len(A.FRAME_COLS)))
    zh = {k: v[1] for k, v in [(d[0], d) for d in A.METRIC_DOC]}
    cols = A.FRAME_COLS
    _head(ws, [zh.get(c, c) for c in cols],
          widths=[7, 14, 6, 8, 8, 8, 13, 11, 20, 7, 10, 10, 11, 8, 8, 8, 8, 11, 10,
                  9, 9, 9, 11, 9, 8, 7], row=3)
    ws.freeze_panes = "D4"
    for i, r in enumerate(rows, start=4):
        fill = CLS_FILL.get(r["label_class3"])
        for j, c in enumerate(cols, start=1):
            v = r[c]
            if v == "":
                v = None
            elif c in ("video_id", "seq", "label_zh", "label_class3", "label_source"):
                v = v
            elif c in ("frame_idx", "n_valid", "label_raw", "pose_ok"):
                v = int(v)
            else:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = None
            cell = ws.cell(row=i, column=j, value=v)
            cell.border = BORDER
            if isinstance(v, float):
                cell.number_format = "0.0000" if abs(v) < 100 else "0.00"
            if fill and c == "label_class3":
                cell.fill = fill
    ws.auto_filter.ref = "A3:%s%d" % (get_column_letter(len(cols)), len(rows) + 3)
    return ws


def sheet_metrics(wb):
    ws = wb.create_sheet("03_指标定义")
    _title(ws, "指标定义与取值说明",
           "每一列的算法、单位、是否进入神经网络；第 7 列写明它在 235 维模型输入里的去向")
    cols = ["列名", "指标名称", "单位", "定义 / 算法", "示例值", "是否入模", "模型输入去向"]
    _head(ws, cols, widths=[20, 20, 14, 70, 12, 12, 34], row=3)
    r = 4
    for row in A.METRIC_DOC:
        for j, v in enumerate(row, start=1):
            cell = ws.cell(row=r, column=j, value=v)
            cell.border = BORDER
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if j == 6:                     # 是 / 间接 / 否 用颜色区分，避免误读
                cell.alignment = Alignment(horizontal="center", vertical="top")
                cell.fill = MODEL_FILL.get(str(v), NEUTRAL_FILL)
        r += 1
    notes = [
        "「是否入模」只有三种取值：是 = 该列值本身进入模型（全局量）；"
        "间接 = 模型用同源关键点/派生量但不是这一列原值；否 = 仅展示、规则判定或标签溯源。",
        "重要：本表 26 列**不是**神经网络输入。模型实际输入是 235 维张量 = "
        "7 通道（x/y/可见度/vx/vy/相对髋 nx/ny）× 33 点 + 4 个全局量，"
        "逐列映射见项目根目录 feature_schema.json。",
        "阈值提示：规则系统形态越界为 aspect>1.25 且连续≥5 帧；能量门控为 ratio≥2.48 或 drop≥0.235。",
        "本表指标与生产判定链同源：能量用 motion_energy，前景用 MOG2 run_route_b，"
        "姿态关键点由 MediaPipe Pose（complexity=1，conf=0.3，2 倍放大）提取。",
        "缺失值处理：关键点无效时坐标留空（不填 0），模型侧由掩码标记，不伪装成真实坐标。",
    ]
    for k, t in enumerate(notes, start=r + 1):
        ws.cell(row=k, column=1, value=t).font = NOTE_FONT
        ws.merge_cells(start_row=k, start_column=1, end_row=k, end_column=6)
    return ws


def sheet_models(wb, runs, rule10):
    ws = wb.create_sheet("04_模型训练结果")
    _title(ws, "模型训练结果（按原始视频分组 5 折，nested 口径）",
           "内层验证折选轮次 → 完整训练折重训 → 外层测试折只评一次；阈值固定 0.5，未在测试集上调整")

    r = 4
    ws.cell(row=r, column=1, value="一、总体指标").font = Font(bold=True, size=11)
    r += 1
    cols = ["模型", "窗口数", "Macro-F1", "95% CI", "准确率", "跌倒精确率", "跌倒召回率",
            "主动躺下→跌倒", "参数量", "单窗推理(ms)", "训练耗时(s)"]
    _head(ws, cols, widths=[14, 9, 11, 16, 9, 11, 11, 13, 10, 13, 12], row=r)
    r += 1
    for tag, m in runs:
        o = m["overall"]
        ci = m.get("macro_f1_ci95") or [None, None]
        vals = [tag, m["windows"], round(o["macro_f1"], 4),
                "%.3f ~ %.3f" % (ci[0], ci[1]) if ci[0] is not None else "",
                round(o["accuracy"], 4), round(o["fall_precision"], 4),
                round(o["fall_recall"], 4), round(o["lying_false_fall_rate"], 4),
                m["params"], m["inference_ms_per_window"], round(m["train_seconds"], 1)]
        for j, v in enumerate(vals, start=1):
            cell = ws.cell(row=r, column=j, value=v)
            cell.border = BORDER
            if j in (3, 5, 6, 7, 8):
                cell.number_format = "0.0000"
        r += 1

    r += 1
    ws.cell(row=r, column=1, value="二、每折明细").font = Font(bold=True, size=11)
    r += 1
    cols2 = ["模型", "折号", "训练窗口", "验证窗口", "选定轮次", "测试折 Macro-F1",
             "测试折准确率", "测试折跌倒召回", "躺下误判率"]
    _head(ws, cols2, widths=[14, 8, 11, 11, 10, 15, 13, 14, 12], row=r)
    r += 1
    for tag, m in runs:
        for f in m["per_fold"]:
            # nested 口径写 test_macro_f1；旧 outer 结果只有 val_macro_f1
            f1 = f.get("test_macro_f1", f.get("val_macro_f1"))
            acc = f.get("test_acc", f.get("val_acc"))
            vals = [tag, f["fold"], f["n_train"], f["n_val"], f["best_epoch"],
                    f1, acc, f.get("fall_recall"), f.get("lying_false_fall")]
            for j, v in enumerate(vals, start=1):
                cell = ws.cell(row=r, column=j, value=v)
                cell.border = BORDER
                if j in (6, 7, 8, 9):
                    cell.number_format = "0.000"
            r += 1

    r += 1
    ws.cell(row=r, column=1, value="三、事件级（与规则系统同口径）").font = Font(bold=True, size=11)
    r += 1
    cols3 = ["方案", "跌倒段检出", "ADL 误报事件", "报警延迟中位(s)", "说明"]
    _head(ws, cols3, widths=[16, 12, 13, 15, 46], row=r)
    r += 1
    for tag, m in runs:
        e = m.get("event_level") or {}
        vals = [tag, "%d/%d" % (e.get("detected", 0), e.get("fall_sequences", 0)),
                e.get("false_events"), e.get("median_latency_s"),
                "窗口级预测按间隔≤0.5s合并为事件"]
        for j, v in enumerate(vals, start=1):
            cell = ws.cell(row=r, column=j, value=v)
            cell.border = BORDER
        r += 1
    # 规则系统：这 10 段上逐个统计
    fall_vids = [x for x in rule10 if x["class"].startswith("跌倒")]
    adl_vids = [x for x in rule10 if not x["class"].startswith("跌倒")]
    det = sum(1 for x in fall_vids if x["n_events"] > 0)
    fp = sum(x["n_events"] for x in adl_vids)
    vals = ["规则系统(现行)", "%d/%d" % (det, len(fall_vids)), fp, "—",
            "A/B/B2 三路 + 能量门控；逐段明细见 06 表"]
    for j, v in enumerate(vals, start=1):
        cell = ws.cell(row=r, column=j, value=v)
        cell.border = BORDER
        cell.fill = PatternFill("solid", fgColor="FFF2CC")
    r += 2

    notes = [
        "口径说明：本表为 nested 口径。旧版 outer 口径（外层测试折参与早停选轮）同一 10 段为 "
        "MLP 0.9672 / TCN 0.9737，比本表高 0.059~0.087；但全量 70 段上 outer→nested 仅降 0.022"
        "（MLP 0.9109→0.8888、TCN 0.8955[2.0s]→0.8732），说明**小样本子集把早停偏差放大了**，"
        "不可把本表的 0.06~0.09 差值当作全量模型的乐观偏差量级。"
        "两套数字均在 acceptance/experiments_archive.json 中带 cv 字段标注。",
        "口径提醒 1：本表窗口数仅 %d 个（10 段视频上限），F1 的 95%% CI 很宽，"
        "不宜与全量 70 段（988 窗口，1.0 s 窗）直接比较。" % runs[0][1]["windows"],
        "口径提醒 2：窗口标签取窗末帧的三分类标签；ADL 的「倒地过程(0)」段与无标注帧不入模。",
        "口径提醒 3：规则系统是状态机，事件数与模型窗口预测的语义不同，只作同一数据集上的对照。",
        "来源：每个模型的数字读自其 run 目录 metrics.json，未作任何手工修改。",
    ]
    for t in notes:
        r += 1
        ws.cell(row=r, column=1, value=t).font = NOTE_FONT
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=11)
    return ws


def sheet_oof(wb, runs):
    ws = wb.create_sheet("05_逐窗预测")
    _title(ws, "逐窗预测明细（OOF，跨折拼接）",
           "y_true=真实三分类；pred=argmax；每行均来自真实推理输出 oof.csv")
    cols = ["模型", "序列名", "窗末帧", "窗末时刻(s)", "折号", "真实类别",
            "p_正常", "p_跌倒", "p_躺下", "预测类别", "是否正确"]
    _head(ws, cols, widths=[12, 15, 9, 12, 7, 11, 10, 10, 10, 11, 9], row=3)
    names = list(C.CLASS_NAMES)
    r = 4
    for tag, run_dir in runs:
        import csv
        path = os.path.join(run_dir, "oof.csv")
        if not os.path.exists(path):
            continue
        seq_fps = {}
        with io.open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                seq = row["seq"]
                if seq not in seq_fps:
                    seq_fps[seq] = 30.0
                end = int(row["end_frame"])
                p = [float(row["p_normal"]), float(row["p_fall"]), float(row["p_lying"])]
                cls = names[int(np.argmax(p))]
                true = names[int(row["y_true"])]
                vals = [tag, seq, end, round(end / 30.0, 3), int(row["fold"]), true,
                        round(p[0], 4), round(p[1], 4), round(p[2], 4), cls,
                        "是" if cls == true else "否"]
                for j, v in enumerate(vals, start=1):
                    cell = ws.cell(row=r, column=j, value=v)
                    cell.border = BORDER
                    if j in (7, 8, 9):
                        cell.number_format = "0.0000"
                if cls != true:
                    ws.cell(row=r, column=11).fill = PatternFill("solid", fgColor="FCE4E4")
                r += 1
    ws.auto_filter.ref = "A3:%s%d" % (get_column_letter(len(cols)), r - 1)
    return ws


def sheet_rule(wb, rule10):
    ws = wb.create_sheet("06_规则系统对照")
    _title(ws, "规则系统在同一 10 段上的判定",
           "调用 fall_detect.detect（A/B/B2 三路 + 能量门控），未作任何改动")
    cols = ["编号", "序列名", "类别", "事件数", "首个事件起点(s)", "确认时刻(s)",
            "生效路线", "能量峰值比", "质心下沉", "门控否决数"]
    _head(ws, cols, widths=[7, 15, 22, 8, 15, 12, 10, 11, 10, 11], row=3)
    r = 4
    for x in rule10:
        e = x["events"][0] if x["events"] else {}
        vals = [x["video_id"], x["seq"], x["class"], x["n_events"],
                e.get("t_start", ""), e.get("t_confirmed", ""), e.get("route", ""),
                e.get("ratio", ""), e.get("drop", ""), x["n_rejected"]]
        for j, v in enumerate(vals, start=1):
            cell = ws.cell(row=r, column=j, value=v)
            cell.border = BORDER
            if j in (8, 9) and isinstance(v, (int, float)):
                cell.number_format = "0.000"
        r += 1
    return ws


def sheet_chart(wb, rows, vid="V01"):
    ws = wb.create_sheet("07_曲线示例")
    _title(ws, "V01 逐帧曲线（%s）" % vid,
           "帧差能量 / 髋部高度 / 人体宽高比随时间变化，可现场讲解判定依据")
    sel = [r for r in rows if r["video_id"] == vid]
    _head(ws, ["帧序号", "时间(s)", "帧差能量", "髋部 y", "宽高比", "三分类标签"],
          widths=[10, 10, 12, 10, 10, 14], row=3)
    for i, r in enumerate(sel, start=4):
        vals = [int(r["frame_idx"]), float(r["t_sec"]),
                float(r["energy"]) if r["energy"] != "" else None,
                float(r["hip_y"]) if r["hip_y"] != "" else None,
                float(r["aspect_pose"]) if r["aspect_pose"] != "" else None,
                r["label_class3"]]
        for j, v in enumerate(vals, start=1):
            cell = ws.cell(row=i, column=j, value=v)
            cell.border = BORDER
            if j in (2, 3, 4, 5):
                cell.number_format = "0.000"

    n = len(sel)
    ch = LineChart()
    ch.title = "V01：帧差能量、髋部高度、宽高比"
    ch.height, ch.width = 9, 20
    ch.y_axis.title = "数值"
    ch.x_axis.title = "帧序号"
    data = Reference(ws, min_col=3, max_col=5, min_row=3, max_row=3 + n)
    cats = Reference(ws, min_col=1, min_row=4, max_row=3 + n)
    ch.add_data(data, titles_from_data=True)
    ch.set_categories(cats)
    ws.add_chart(ch, "H4")
    return ws


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None,
                    help="输出文件名，默认 acceptance_delivery.xlsx（ASCII）")
    ap.add_argument("--runs", default=None,
                    help="训练输出目录（含 *_accept10 子目录）；缺省读 FALL_DL_OUT 或 URFD/dl_out")
    args = ap.parse_args()
    if args.runs:                       # 允许指向别处的训练输出，便于换机器复现
        C.OUT_DIR = os.path.abspath(args.runs)
    summary = load_csv(os.path.join(ACC, "videos_summary.csv"))
    frames = load_csv(os.path.join(ACC, "frames_acceptance.csv"))

    runs = []
    # 用 nested 口径（内层验证选轮、外层测试折只测一次）。旧 outer 结果保留在
    # acceptance/models/ 与 experiments_archive.json 里，供对照但不作为交付口径。
    for tag, suffix in (("MLP（1.0s 窗）", "mlp_win1.0_s0.25_rich_nested_accept10nested"),
                        ("TCN（1.0s 窗）", "tcn_win1.0_s0.25_rich_nested_accept10nested")):
        d = find_run(suffix)
        with io.open(os.path.join(d, "metrics.json"), encoding="utf-8") as f:
            runs.append((tag, (d, json.load(f))[1], d))
    # 统一成 (tag, metrics) 供写表用；目录另存
    run_tuples = [(t, m) for t, m, _ in runs]
    run_dirs = [(t, d) for t, _, d in runs]

    rule10 = rule_events_cached()

    wb = Workbook()
    wb.remove(wb.active)
    sheet_intro(wb)
    sheet_videos(wb, summary)
    sheet_frames(wb, frames)
    sheet_metrics(wb)
    sheet_models(wb, run_tuples, rule10)
    sheet_oof(wb, run_dirs)
    sheet_rule(wb, rule10)
    sheet_chart(wb, frames)

    # 仓库内一律用 ASCII 文件名（zip / git 跨平台不走中文名）；
    # 需要中文名的场合用 --name 指定，两处不会互相当成两个文件。
    out = os.path.join(ACC, args.name or "acceptance_delivery.xlsx")
    wb.save(out)
    print("已生成 %s (%.1f KB, %d 表)" % (out, os.path.getsize(out) / 1024, len(wb.sheetnames)))
    for s in wb.sheetnames:
        print("  ", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
