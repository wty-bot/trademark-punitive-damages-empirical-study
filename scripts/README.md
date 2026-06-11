# scripts

本目录只保留公开复现所需的正式入口脚本。

## 当前保留范围

- Stage1 文书转换入口
- Stage2 结构化抽取入口
- Stage3 变量提取统一入口
- Stage4 正式实证分析入口

## 当前入口设计

### Stage1

- `stage1_convert_doc_to_docx.py`

### Stage2

- `stage2_extract_docx_to_json.py`
- `stage2_structure_docx_to_json.py`

其中 `stage2_structure_docx_to_json.py` 已合并不同对象入口：

- 默认处理主样本
- `--profile other_provinces` 处理其他省份补充样本

### Stage3

- `stage3_extract_variables_from_stage2_json.py`

其中：

- 默认用于 p01-p04
- `--profile p05` 用于暴露分组提取

### Stage4

- `stage4_empirical_phase1_prepare_analysis_dataset.py`
- `stage4_empirical_phase2_descriptive_tables.py`
- `stage4_empirical_phase3_event_study.py`
- `stage4_empirical_phase4_did_regressions.py`
- `stage4_empirical_phase5_mechanism_analysis.py`
- `stage4_empirical_phase5b_damage_amount_cleaning.py`
- `stage4_empirical_phase6_identification_checks.py`
- `stage4_empirical_phase7_run_robustness_suite.py`
- `stage4_empirical_phase8_cits_validation.py`
- `stage4_empirical_phase9_dynamic_did_event_study.py`

其中统一入口已经收口：

- Phase6：通过参数选择 `c1-c5` 和 summary
- Phase7：通过参数选择 `r1-r11` 与 `region_fe`
- Phase8：通过参数选择 `2019` / `2021` 节点

## 当前不再保留

以下类型脚本已经从公开仓库移除：

- PPT 生成、插页、嵌图和演示辅助脚本
- pilot / probe / audit 脚本
- 一次性 repair / resume / sampling / exploration 类脚本
- 与 `src/` 重复、但不构成正式复现链的薄包装脚本
- 同类工作拆成多个对象入口的旧脚本

## 维护原则

- `scripts/` 只保留外部读者需要直接运行的正式入口
- 可复用逻辑尽量沉淀到 `src/`
- 同一工作流优先收口为单入口，再通过参数区分对象、检验或节点
- 涉及中文文本读写时，显式使用 UTF-8
