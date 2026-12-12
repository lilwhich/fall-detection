# 验收交付数据（10 段视频）

本目录是课程验收的全部数据产物，**所有数字来自真实运行**，可用根目录 README 的命令重跑。

| 文件 | 内容 |
|---|---|
| `acceptance_delivery.xlsx`（本机亦可生成中文名版） | **8 个工作表**：说明 / 视频信息 / 逐帧特征 / 指标定义（含「是否入模」「模型输入去向」） / 模型训练结果 / 逐窗预测 / 规则系统对照 / 曲线示例 |
| `frames_acceptance.csv` | 逐帧特征 1841 行 × 26 列，含视频编号、帧号、时间戳、**官方真实标签** |
| `videos_summary.csv` | 10 段视频的类别、帧率、帧数、时长、姿态检出率、各标签帧数 |
| `manifest.json` | 视频清单 + 指标定义（机器可读，演示台 `/api/acceptance` 读它） |
| `experiments_archive.json` | 全部真实实验指标，带 `cv` 字段区分 nested / outer 口径（演示台 `/api/experiments` 读它） |
| `seqs_accept10.txt` | 训练用序列白名单，供 `dl.train --seqs` 使用 |
| `rule10.json` | 规则系统在同一 10 段上的事件与门控证据 |
| `models_nested/{mlp,tcn}/` | **nested 口径**（内层选轮、测试折不参与早停）的 5 折权重，演示台优先使用 |
| `models/{mlp,tcn}/` | **outer 口径**历史权重，保留追溯（指标偏乐观） |

两套权重的 `metrics.json` 都原样保留，`SOURCE.txt` 记录各自的训练运行目录名。

## 权重从哪来（优先 nested）

权重是二进制产物，**不入库**（`*.pt` / `*.npz` 在 `.gitignore` 里）。
从 [Release models-v1](https://github.com/lilwhich/fall-detection/releases/tag/models-v1) 下载：

| 包 | 解压到 | 用途 |
|---|---|---|
| `fall-detection-models-nested-v1.zip`（**优先**） | `acceptance/models_nested/` | 演示台实际使用的 nested 口径权重 |
| `fall-detection-models-v1.zip`（可选） | `acceptance/models/` | 只为复现历史 outer 结果，指标偏乐观 |

nested 包 SHA-256：`f6efc918fce7f928509a27760be05fd9bc73a35ba206229a6cc4ae845f613deb`
（取自 Release 发布记录；下载后请自行校验，不一致就别用）。

```powershell
Get-FileHash .\fall-detection-models-nested-v1.zip -Algorithm SHA256 | Format-List
Expand-Archive .\fall-detection-models-nested-v1.zip -DestinationPath .
python -m dl.registry          # 每个模型应显示 OK ... 折=5
```

```bash
sha256sum fall-detection-models-nested-v1.zip && unzip fall-detection-models-nested-v1.zip -d .
```

**放错目录的典型现象**：`python -m dl.registry` 显示 `missing`，
或演示台 MLP/TCN 按钮置灰并提示「权重目录不存在」——把解压出的 `models_nested/`
移到 `acceptance/` 下即可（正确路径是 `acceptance/models_nested/{mlp,tcn}/`）。
维度不符（`incompatible`）说明权重与当前特征层版本不匹配，换用 Release 包或按根 README 重训。

## 标签来源（验收要点）

逐帧标签**全部来自 URFD 官方 CSV**：`-1` 跌倒前 / `0` 倒地过程 / `1` 倒地后；
官方无标注的帧记 `-2` 并在 CSV 中标注「无标注」，**没有任何一帧使用模型预测作为标签**。
`label_source` 列写明来源文件（`urfall-cam0-falls.csv` / `urfall-cam0-adls.csv`），可逐行回溯。

`tests/test_acceptance.py` 会逐行重新读取官方 CSV 与交付表比对（40 项检查；
缺 URFD 数据时该项标 SKIP 而不是伪装通过），可用 `python tests/test_acceptance.py --strict` 复核。

## 视频选择规则

5 折 ×（1 段跌倒 + 1 段日常活动），共 10 段：

| 编号 | 序列 | 类别 | 折 |
|---|---|---|---|
| V01 | fall-20-cam0 | 跌倒 | 0 |
| V02 | adl-35-cam0 | 日常活动（含主动躺下） | 0 |
| V03 | fall-06-cam0 | 跌倒 | 1 |
| V04 | adl-31-cam0 | 日常活动（含主动躺下） | 1 |
| V05 | fall-02-cam0 | 跌倒 | 2 |
| V06 | adl-32-cam0 | 日常活动（含主动躺下） | 2 |
| V07 | fall-03-cam0 | 跌倒 | 3 |
| V08 | adl-33-cam0 | 日常活动（含主动躺下） | 3 |
| V09 | fall-09-cam0 | 跌倒 | 4 |
| V10 | adl-34-cam0 | 日常活动（含主动躺下） | 4 |

筛选条件：姿态检出率 ≥ 97%、标注完整、ADL 段均含主动躺下帧（保证第三类有样本）。
**这是可用性筛选后的子集，每折只有 2 段视频，指标方差远大于全量**；
不能说它「更容易」或「更难」——nested 口径下它与全量无显著差异（见下）。
全量 70 段的结论见 `../docs/dl_results.md`。

## 口径提醒

- **两种交叉验证口径并存，不要混用**：
  - `nested`（可信）：外层测试折不参与选轮。MLP Macro-F1 **0.8806**、TCN **0.9144**。
  - `outer`（历史，偏乐观）：测试折参与早停选轮。MLP 0.9672、TCN 0.9737。
  `experiments_archive.json` 里每条记录都带 `cv` 字段。
- **这个 0.06~0.09 的差值是小样本放大后的结果，不能外推到全量**：
  同一 MLP、同一 1.0 s 窗，全量 70 段 outer 0.9109 → nested **0.8888**，只降 0.022
  （TCN nested 全量为 0.8732）。每折训练量从 8 段涨到 56 段后，早停能「抄到的答案」被摊薄。
- 152 个窗口，Macro-F1 的 95% CI 宽约 ±0.12，**不可与全量 70 段（988 窗口）直接比较**，
  也不可把本表的 0.88 当作「模型在全量上的水平」。
- 事件级判据固定 `argmax == fall`，阈值 0.5，**未在任何测试视频上调整过**。
