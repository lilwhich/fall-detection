# 项目审计报告 v2（2026-12-11）

> **快照说明**：本文记录的是 2026-12-11 的状态，其中的测试项数（17 / 28 / 22 等）是当时的计数。
> 2026-12-12 的交付前审计把测试改成了 PASS/FAIL/SKIP 三态并补了浏览器交互，
> 现为 **264 项**（`python tests/run_all.py --strict`）。两者数字不同属正常，**以 README 与测试报告为准**。

> 审计对象：`lilwhich/fall-detection` 主分支 `main`，HEAD `32e1b1d`（本地 `Desktop\fall-detection\` 一致）。
> 原则：只陈述可核对的事实，每条结论都给出文件路径与行号依据。
> 本报告**不含建议性推测**；所有"待修"项均在后续章节给出处置状态。

---

## 一、模块状态总表

图例：✅ 已实现且有运行证据 ｜ ⚠️ 有代码但未接入系统 ｜ ❌ 存在缺陷 ｜ 🗑 冗余/重复

| 模块 | 文件 | 状态 | 依据 |
|---|---|---|---|
| 规则判定入口 | `fall_detect.py` `detect()` | ✅ | 17 项回归测试锁定 1.mp4 @2.03s(B)、2.mp4 @1.08s(A) |
| 五级判定链 | `fall_detect.py` `CFG` | ✅ | `docs/energy_gate.md` 与代码一致（2.48 / 0.235 / or） |
| 演示服务 | `app.py` 423 行 | ⚠️ | `/api/process` 只调 `pipeline.process` → `fd.detect()`，**无模型选择** |
| 处理管线 | `pipeline.py` | ⚠️ | 产出分屏/特写/时间轴，全部基于规则系统 |
| 前端 | `demo.html` 523 行 | ⚠️ | 单页 + 视频标签页；有「验收数据」折叠卡，无模型切换、无三分类概率 |
| 姿态提取（训练口径） | `dl/data/pose_extract.py` | ✅ | conf 0.3 + `pose_scale_for` 放大，与 `dump_kp.py` 一致；已被跨机位实验使用 |
| 姿态提取（推理口径） | `dl/predict.py:103` | ❌ | conf **0.5 且不放大**，与训练不一致；同一功能两份实现 |
| 因果特征 | `dl/data/features.py` | ✅ | 7 通道 × 33 点 + 4 全局量 = **235 维**，全部差分因果 |
| 建窗 | `dl/data/window.py` | ✅ | 按秒建窗、按序列分折、窗末帧定标签 |
| TCN | `dl/models/tcn.py` | ✅ | 115,267 参数，单窗 1.61 ms（`metrics.json` 实测） |
| MLP | `dl/models/tcn.py` `MLP` | ✅ | 60,675 参数，单窗 0.27 ms |
| ST-GCN | `dl/models/stgcn.py` | ✅ 但效果差 | 全量 event F1 0.696；解码时已如实记录 |
| 因果归一化 | `dl/models/norm.py` | ✅ | 有 `test_dl.py` 因果性测试（延长序列后早期输出不变） |
| 训练入口 | `dl/train.py` | ❌ | **早停用外层测试折**（第 150/156 行），见第三节 |
| 统一评价 | `dl/evaluate.py` | ✅ | bootstrap 按序列聚类 |
| 在线推理 | `dl/predict.py` | ⚠️ | 只能命令行跑单序列，未接入 HTTP |
| Excel 生成 | `dl/build_acceptance_xlsx.py` 459 行 | ✅ | 8 表，1841 行 × 26 列 |
| 逐帧指标提取 | `dl/acceptance.py` | ✅ | 复用生产 `motion_energy` / `run_route_b` |
| 模型权重 | `acceptance/models/{mlp,tcn}/*.pt` | ✅ | 各 5 折 + norm.npz；`in_dim=235` 已核验 |
| 17 项回归测试 | `tests/test_regression.py` | ✅ | 全通过 |
| DL 测试 | `tests/test_dl.py` 186 行 | ✅ | 28 项，全通过 |
| 验收一致性测试 | `tests/test_acceptance.py` 171 行 | ✅ | 22 项，全通过 |
| 依赖清单 | `requirements.txt` | ❌ | **缺 torch / scikit-learn / openpyxl**，见第五节 |
| 文档 | `README.md`、`docs/*.md` | ⚠️ | 内容新，但缺「模型推理」一节；验收章描述的是静态展示 |

---

## 二、特征维度：235 与 26 是两套东西，不是同一个 bug

这是最容易被误判为"不一致"的地方，实测结论如下。

### A. 模型真实输入 = 235 维（`dl/data/features.py`）

`CHANNELS["rich"] = (x, y, vis, vx, vy, nx, ny)` → **7 × 33 = 231**，
`flat_tensor` 再拼 4 个全局量：`hip_y`、`torso_len`、`n_valid`、`vis_mean` → **235**。

权重已核验：`acceptance/models/mlp/fold0.pt` 与 `tcn/fold0.pt` 的 `in_dim` **均为 235**。

### B. Excel 逐帧表 = 26 列（`dl/acceptance.py` `FRAME_COLS`）

`video_id, seq, fps, frame_idx, t_sec, label_raw, label_zh, label_class3, label_source,
pose_ok, aspect_pose, aspect_fg, fg_area_frac, hip_x, hip_y, sho_x, sho_y,
torso_angle_deg, torso_len_px, center_x, center_y, disp_px, speed_norm_ps, energy, vis_mean, n_valid`

其中**只有 9 列与模型输入同源**（`hip_x/hip_y/sho_x/sho_y/torso_len_px/torso_angle_deg/
center_x/center_y/vis_mean`），其余是展示/监督/溯源列。

### C. 结论

两套维度**不冲突**：235 是逐点张量，26 是逐帧汇总。强行"统一成同维度"会破坏模型输入。

但存在**一处真实的错误标记**：`METRIC_DOC`（`dl/acceptance.py:63-90`）把
`aspect_pose`、`aspect_fg`、`fg_area_frac`、`disp_px`、`energy`、`speed_norm_ps` 一律标为 `in_model="是"`。
实测这 6 列**都不在 235 维输入里**——`aspect` 是包围盒宽高比，模型只有原始 `x/y` 与相对髋坐标，
没有宽高比通道。这属于"错误标记"，会误导评审。→ 已在 P0 修正（见第七节）。

---

## 三、模型评估：确认存在早停泄漏

`dl/train.py:150`：

```python
pva = predict(model, Xva, Mva)                       # Xva = 外层测试折
f1  = E.classification_metrics(yva, pva.argmax(1))["macro_f1"]
if f1 > best["f1"] + 1e-5:                           # 用测试折 F1 选轮次
    best = {...}
```

`Xva` 就是本折的**测试序列**（`va = np.where(folds == k)[0]`，第 210 行）。也就是说：

- 早停轮次由测试折选出 → 测试折参与了训练过程决策
- 报告的 `val_macro_f1` 是"在测试折上挑最好那一轮"的结果 → **乐观偏差**
- 归一化参数确实只用训练折（第 205-209 行），这一点没问题

**影响量级**：不能从现有文件反推偏差大小（需要重跑）。已按第四节改为嵌套交叉验证，并用新目录产出真实对比。

补充：`--folds 0` 时只跑单折，`val` 也就是测试折，同样受影响。

---

## 四、待修清单（按优先级）

| # | 问题 | 位置 | 严重度 | 处置 |
|---|---|---|---|---|
| 1 | 网页只有规则检测，MLP/TCN 未接入 | `app.py:/api/process`、`pipeline.py` | 高（验收核心） | P0-3 |
| 2 | 早停用测试折 | `dl/train.py:150` | 高（结论可信度） | P0-2 |
| 3 | 依赖清单缺 torch / sklearn / openpyxl | `requirements.txt` | 高（换机器必失败） | P1-1 |
| 4 | Excel 指标定义 6 列误标"入模" | `dl/acceptance.py:77-90` | 中（评审会查） | P0-2b |
| 5 | 推理姿态参数与训练不一致 | `dl/predict.py:103` | 中 | P0-3（改用 `pose_extract`） |
| 6 | 同一功能两份姿态提取 | `predict.read_video_kp` vs `pose_extract.extract` | 中（重复代码） | P0-3（删前者） |
| 7 | 无推理日志、无上传大小上限 | `app.py:api_upload` | 中 | P1-3 |
| 8 | README 缺推理流程 | `README.md` | 低 | P1-4 |
| 9 | `stgcn.py` 与 `tcn.py` 重复 `CausalConv1d` | `dl/models/` | 低（可接受） | 保留，注释说明 |

---

## 五、依赖缺口（实测）

`requirements.txt` 当前只有 5 行：`mediapipe, opencv-python, numpy, pillow, matplotlib`。

但代码中：

| 包 | 被引用文件数 | 未声明 |
|---|---|---|
| `torch` | 5（`tcn.py` `stgcn.py` `norm.py` `train.py` `predict.py`） | ❌ |
| `scikit-learn` | 1（`evaluate.py`） | ❌ |
| `openpyxl` | 4（`build_acceptance_xlsx.py` `tests/test_acceptance.py` 等） | ❌ |

后果：干净环境 `pip install -r requirements.txt` 后，规则模式可跑，但训练、评测、Excel 导出全部 ImportError。

---

## 六、已确认可用的事实（不要重跑）

- 两段课内视频：1.mp4 → 1 次 @2.03s（B 路，ratio 2.7837）；2.mp4 → 1 次 @1.08s（A 路，ratio 6.0373）
- 17 项回归测试全通过（未改动 `fall_detect.py`）
- 10 段验收子集：MLP Macro-F1 0.9672、TCN 0.9737（CI 重叠），事件级各 5/5、0 误报
- 全量 70 段（旧口径，含早停偏差）：MLP event F1 0.881、TCN 0.825、ST-GCN 0.696、规则 0.703
- 跨机位：2.mp4 上 MLP 1.0s 延迟 +0.11s；1.mp4 姿态率仅 34%（上游失败）

---

## 七、实施计划与状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0-1 | 本审计报告 | ✅ 本文件 |
| P0-2 | `dl/train.py` 增加 `--cv nested`，新目录产出 | 见第八节 |
| P0-2b | `feature_schema.json` + 修正 Excel 误标 | 见第八节 |
| P0-3 | `dl/registry.py` + `dl/infer.py`，接入 `/api/process` | 见第八节 |
| P1-1 | requirements 分层 | 见第八节 |
| P1-2 | 前端六页 + 模型切换 | 见第八节 |
| P1-3 | 推理日志 / 上传安全 | 见第八节 |
| P1-4 | README 复现说明 | 见第八节 |

> 第八节由后续实现步骤追加，记录每项的实际改动与运行结果。
