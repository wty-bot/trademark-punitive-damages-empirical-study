# data

本目录存放研究数据与中间数据结果。

## 当前结构

- `source/`：原始下载材料、解压文书和 DOCX 转换结果
- `stage2_structured/`：Stage2 主结构化 JSON
- `stage2_structured_other_provinces/`：其他省份补充结构化 JSON
- `stage3_variables/`：Stage3 变量提取结果
- `raw/`：早期保留的数据目录，如后续确认无依赖可再单独整理

## 保留原则

- `source/` 视为原始证据链，原则上不改名、不覆盖。
- Stage2、Stage3 结果作为可复现中间数据保留在仓库内。
- 所有 `_CHECKPOINT_RECORDS`、`_CHECKPOINT_FAILURES`、`_FAILED_RECORDS` 目录保留，作为批量处理过程的证据链。

## 使用约定

- 正式统计表、图表和回归结果放在 `output/`，不放回 `data/`。
- 涉及中文路径、JSON、CSV 的读写应显式使用 UTF-8。
- 若后续新增数据来源，应在仓库根 `README.md` 中补充来源、时间范围和用途说明。
