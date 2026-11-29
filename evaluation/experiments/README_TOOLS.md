# tools —— 算法评测工具

本目录存放**离线评测脚本**与**评测数据**，不参与线上查重流程。
按评测流程分阶段归档，每个文件夹对应一个环节。

```
tools\
├── README.md                  ← 本文件
├── 00_评测数据\               ← 共享数据（语料 + 标注集）
├── 01_语料构建\
├── 02_抄袭标注\
├── 03_域内评测\
├── 04_判别力分析\
├── 05_显著性检验\
├── 06_交叉验证\
├── 07_外部基线\
└── 08_系统校验\
```

## 各文件夹说明

| 文件夹 | 作用 | 关键文件 |
|---|---|---|
| `00_评测数据` | **共享数据**：作业语料与标注集，供其余脚本读取 | `domain_corpus.json`（各批次语料）、`label_v2_G_云计算.json`（465 对标注入） |
| `01_语料构建` | 从 `domain_data\` 批量提取文本，按批次汇总为语料 | `build_corpus.py` |
| `02_抄袭标注` | 按「文字复制比」构建标注集：屏蔽题干与跨文档高频公共表述 | `label_v2.py` |
| `03_域内评测` | 各权重组合横向对比、按直接证据口径计算 Acc/P/R/F1 | `compare_clean.py`、`eval_evidence.py` |
| `04_判别力分析` | 各分支 AUC、分支间相关性、改写识别能力验证 | `auc_probe.py`、`probe_rewrite.py` |
| `05_显著性检验` | McNemar 配对检验 + 文档级 Bootstrap 置信区间 | `mcnemar_test.py` |
| `06_交叉验证` | 按文档分组的 5 折交叉验证（两种权重策略） | `cv5_test.py`、`cv5_fixed_weight.py` |
| `07_外部基线` | Sentence-BERT 外部强基线（须在独立环境运行） | `baseline_sbert.py` |
| `08_系统校验` | 发布前前后端全链路校验（需服务已启动） | `verify_frontend.py` |

## 报告生成

每个评测脚本在跑完计算后，**自动生成本环节的 PDF 测试报告**，输出到脚本所在目录，
保证「数据」与「报告」出自同一次运行，不会出现数据已更新而报告滞后的情况。

版式与绘图由 `_报告工具.py` 统一提供（中文字体、表格样式、图表风格），各脚本只提供内容。
报告包含四部分：测试目的、数据结果（表格 + 图表）、说明、结论。

> **隐私说明**：自动生成的 PDF 报告可能包含学生作业示例（真实姓名/学号），按隐私要求仅保留在本地，不随公开仓库发布；需要复核时在本地运行脚本重新生成即可。

| 脚本 | 生成报告 |
|---|---|
| `01_语料构建\build_corpus.py` | `01_语料构建测试报告.pdf` |
| `02_抄袭标注\label_v2.py` | `02_抄袭标注测试报告.pdf` |
| `03_域内评测\compare_clean.py` | `03_域内评测测试报告.pdf` |
| `04_判别力分析\auc_probe.py` | `04_判别力分析测试报告.pdf` |
| `05_显著性检验\mcnemar_test.py` | `05_显著性检验测试报告.pdf` |
| `06_交叉验证\cv5_fixed_weight.py` | `06_交叉验证测试报告.pdf` |
| `07_外部基线\baseline_sbert.py` | `07_外部基线测试报告.pdf` |
| `08_系统校验\verify_frontend.py` | `08_系统校验测试报告.pdf` |

## 数据流向

```
domain_data\  ──(01_语料构建)──►  domain_corpus.json   [00_评测数据]
                                        │
                                        ▼
                                 (02_抄袭标注)
                                        │
                                        ▼
                              label_v2_G_云计算.json   [00_评测数据]
                                        │
            ┌───────────────┬───────────┼───────────┬──────────────┐
            ▼               ▼           ▼           ▼              ▼
       03_域内评测    04_判别力分析  05_显著性  06_交叉验证  07_外部基线
```

共享数据统一放 `00_评测数据`，各脚本通过 `DATA_DIR` 定位；脚本自身产出的结果
（如 `final_eval.json`、`mcnemar_result.json`）写在各自目录下。
**移动脚本时须连同 `00_评测数据` 一起移动**，否则脚本将找不到数据。

## 运行方式

在项目根目录、使用项目虚拟环境执行：

```bat
.venv\Scripts\python.exe tools\01_语料构建\build_corpus.py
.venv\Scripts\python.exe tools\02_抄袭标注\label_v2.py
.venv\Scripts\python.exe tools\03_域内评测\compare_clean.py
.venv\Scripts\python.exe tools\04_判别力分析\auc_probe.py
.venv\Scripts\python.exe tools\05_显著性检验\mcnemar_test.py
.venv\Scripts\python.exe tools\06_交叉验证\cv5_fixed_weight.py
.venv\Scripts\python.exe tools\08_系统校验\verify_frontend.py
```

Sentence-BERT 基线须在独立环境运行（避免污染主环境依赖）：

```bat
set HF_ENDPOINT=https://hf-mirror.com
.venv_sbert\Scripts\python.exe tools\07_外部基线\baseline_sbert.py
```

## 当前标定结论（2026-11-26）

| 项 | 值 |
|---|---|
| 融合权重 | 语义 **0.45** / TF-IDF **0.40** / 词频 **0.15** |
| 等级阈值 | 高度 **0.82** / 轻度 **0.72** / 基本 **0.58** |
| 域内指标（5 折交叉，437 对） | Acc **99.31%**、P **100%**、R 92.31%、F1 **96.00%** |
| 判别力 | 融合 AUC **0.9825** > TF-IDF 0.9785 > 语义 0.8997 |
| 外部基线 | Sentence-BERT：Acc 92.68%、F1 64.44%、291ms（本文 6ms） |

权重与阈值须成对标定，改动其一须重跑 `03_域内评测\compare_clean.py` 并重算等级阈值分位。
