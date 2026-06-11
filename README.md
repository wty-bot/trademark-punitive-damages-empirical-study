# 商标法惩罚性赔偿实证研究

这是一个课程作业交付仓库。仓库的核心用途是保存最终研究报告、课堂展示材料、正式数据结果，以及从裁判文书处理到实证结果生成的最小复现代码链。

研究主题是：2019 年《商标法》提高惩罚性赔偿强度后，该制度是否进入商标侵权司法实践，以及这种变化分别如何体现在诉讼请求、法院支持和赔偿金额强度三个环节。

## 最终成果

- 最终研究报告：`docx/reports/商标法惩罚性赔偿实证研究最终报告.md`
- 课堂展示 PPT：`output/ppt/index.html`
- 正式回归表与检验结果：`output/tables/`
- 正式论文图与研究图：`output/figures/`

如果只需要查看课程作业成果，优先阅读最终研究报告；PPT 是课堂展示版本，表格和图片目录用于核对报告中的数据来源。

## 研究设计概览

- 研究对象：全国公开一审商标侵权民事裁判文书
- 样本窗口：2018-2025 年
- 主政策节点：2019 年 11 月 1 日，即 2019 年修正《商标法》施行日
- 后续规则节点：2021 年 3 月 3 日，最高人民法院知识产权惩罚性赔偿司法解释施行
- 主要方法：差异暴露双重差分、动态 DID、控制中断时间序列、识别假设检验和稳健性检验

本文把更接近惩罚性赔偿适用情形的案件定义为高暴露案件，把缺乏相关触发事实的案件定义为低暴露案件。研究并不把低暴露案件理解为完全不受政策影响的对照组，而是比较高低暴露案件在同一制度变化后的差异化反应。

## 仓库结构

```text
.
├─ data/
│  ├─ raw/                              # 早期结构化处理记录及 checkpoint/failure 留痕
│  ├─ source/                           # 原始文书和转换后的文书材料
│  ├─ stage2_structured/                # Stage2 结构化 JSON 结果
│  ├─ stage2_structured_other_provinces/# 其他省份补充结构化结果
│  └─ stage3_variables/                 # p01-p05 变量提取结果
├─ docx/
│  ├─ reports/                          # 最终研究报告
│  └─ prompts/                          # 变量提取 prompt
├─ output/
│  ├─ tables/                           # 正式分析样本、描述统计、回归结果和检验结果
│  ├─ figures/                          # 正式研究图和论文图
│  └─ ppt/                              # 网页版 PPT
├─ scripts/                             # 按阶段组织的复现入口脚本
├─ src/                                 # 可复用处理代码
└─ README.md
```

仓库已经删除过程审计、试跑探针、小批量测试和 PPT 生成辅助脚本。保留的内容围绕课程作业成果和研究复现展开。

## 数据与变量

主要变量包括：

- `p01`：原告是否明确提出惩罚性赔偿请求。
- `p02`：法院是否支持或实际适用惩罚性赔偿。
- `p03`：赔偿金额与赔偿强度变量，例如 `log(1 + 判赔总额)`。
- `p04`：惩罚性赔偿未被支持时的门槛变量，例如证明困难、计算基数不足、法定赔偿吸收。
- `p05`：案件暴露强度分组变量，用于构造高暴露组和低暴露组。

`data/` 中保留的 `_CHECKPOINT_RECORDS`、`_CHECKPOINT_FAILURES`、`_FAILED_RECORDS` 是数据处理过程的证据链，用于说明批量抽取和失败记录，不属于需要手工阅读的正文材料。

## 最小复现路径

如果需要从原始材料复现核心结果，可以按阶段运行 `scripts/` 中的入口脚本。

### 1. 文书转换

```bash
python scripts/stage1_convert_doc_to_docx.py
```

将原始文书转换为后续结构化处理可读取的 DOCX 文件。

### 2. 文书结构化

```bash
python scripts/stage2_extract_docx_to_json.py
python scripts/stage2_structure_docx_to_json.py
```

生成 Stage2 结构化 JSON。若需要处理其他省份补充样本，可使用 `stage2_structure_docx_to_json.py` 的 profile 参数。

### 3. 变量提取

```bash
python scripts/stage3_extract_variables_from_stage2_json.py
```

从 Stage2 JSON 中提取 p01-p05 变量。变量抽取所用 prompt 保存在 `docx/prompts/`。

### 4. 实证分析

```bash
python scripts/stage4_empirical_phase1_prepare_analysis_dataset.py
python scripts/stage4_empirical_phase2_descriptive_tables.py
python scripts/stage4_empirical_phase4_did_regressions.py
python scripts/stage4_empirical_phase5_mechanism_analysis.py
python scripts/stage4_empirical_phase5b_damage_amount_cleaning.py
python scripts/stage4_empirical_phase6_identification_checks.py --all
python scripts/stage4_empirical_phase7_run_robustness_suite.py --all
python scripts/stage4_empirical_phase8_cits_validation.py --all-nodes
python scripts/stage4_empirical_phase9_dynamic_did_event_study.py
python scripts/stage4_final_report_academic_assets.py
```

上述命令会生成或整理核心分析样本、描述统计、DID 回归、门槛机制结果、赔偿金额结果、识别假设检验、稳健性检验、CITS 结果、动态 DID 结果和最终报告图表。少数脚本可能同时生成过程性审计记录；课程作业交付以 `docx/reports/`、`output/tables/`、`output/figures/` 和 `output/ppt/` 中的正式成果为准。

如果已经保留 `output/tables/` 中的正式结果表，可以只运行最后一个脚本重建最终报告配套论文图：

```bash
python scripts/stage4_final_report_academic_assets.py
```

## 依赖环境

主要依赖：

- Python 3.10+
- pandas
- numpy
- statsmodels
- matplotlib

文书转换和变量抽取可能依赖本地 Office 环境、外部模型 API 或个人运行配置。公开仓库不包含 API key、令牌、代理配置或本地运行私有文件。

## 公开仓库边界

本仓库不是全过程工作记录，而是课程作业的公开交付版本。它保留：

- 最终报告和展示材料
- 正式数据表、研究图和 PPT
- 可复现核心结果的最小代码链
- 变量抽取 prompt 与必要处理留痕

它不保留：

- 审计过程文档
- pilot、probe、debug、sampling 类试跑产物
- 小批量测试代码和对应输出
- PPT 页面生成与修复辅助脚本
- 私人配置、API 密钥和本地运行缓存

## 编码说明

仓库包含中文文件名、中文 Markdown、CSV、JSON 和 HTML。请使用 UTF-8 读写文件。若 Windows 终端中出现乱码，通常是终端显示编码问题，不代表文件本身损坏。
