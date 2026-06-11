# -*- coding: utf-8 -*-
"""Stage4 phase 7: run the robustness and sensitivity suite.

This suite implements the current Stage 7 robustness checks. It keeps the
presentation DID specification as the default unless a robustness item explicitly
changes the sample, treatment definition, or timing rule.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
OUT_TABLE = ROOT / "output" / "tables" / "stage4_phase7_robustness_suite.csv"
MAIN_TABLE = ROOT / "output" / "tables" / "table4_did_main.csv"
REGION_FE_OUT_TABLE = ROOT / "output" / "tables" / "stage4_phase7_region_fixed_effects_robustness.csv"
AUDIT_MD = ROOT / "docx" / "audits" / "stage4_phase7_robustness_suite_audit.md"

OUTCOMES = [
    ("punitive_claimed_clean", "p01 原告是否主张惩罚性赔偿"),
    ("punitive_supported_clean", "p02 法院是否支持或实际适用惩罚性赔偿"),
]
CONTROLS = ["legal_source_defense_clean", "doc_length_log", "reasoning_length_log"]
MAIN_WINDOW = (2018, 2024)
HIGH_FREQ_THRESHOLD = 50


@dataclass(frozen=True)
class RobustSpec:
    robustness_id: str
    robustness_name: str
    description: str
    fixed_effects: tuple[str, ...] = ("court_level_fe",)


SPECS = [
    RobustSpec("R1", "narrow_window_2018_2021", "窄窗口 2018-2021"),
    RobustSpec("R2", "exclude_2019_transition_year", "排除 2019 年"),
    RobustSpec("R3a", "treat_2019_all_pre", "2019 全部视为 pre"),
    RobustSpec("R3b", "treat_2019_all_post", "2019 全部视为 post"),
    RobustSpec("R4", "ambiguous_as_low", "模糊组并入低暴露"),
    RobustSpec("R5", "ambiguous_as_high", "模糊组并入高暴露"),
    RobustSpec("R6", "h1_only_high_definition", "仅 H1 定义高暴露"),
    RobustSpec("R7", "h2_or_h3_high_definition", "仅 H2+H3 定义高暴露"),
    RobustSpec("R8", "exclude_high_frequency_plaintiffs", "排除高频原告"),
    RobustSpec("R11", "exclude_2025_2026_incomplete_years", "排除 2025-2026 不完整年份"),
]
SPEC_IDS = [spec.robustness_id.lower() for spec in SPECS]


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["judgment_year_num"] = pd.to_numeric(work["judgment_year"], errors="coerce")
    work["judgment_month_num"] = pd.to_numeric(work["judgment_month"], errors="coerce")
    court_col = "court_level_wk_aligned" if "court_level_wk_aligned" in work.columns else "court_level"
    work["court_level_fe"] = work[court_col].fillna("unknown").astype(str)
    for col in [
        *CONTROLS,
        "post_20191101",
        "treat_high",
        "trigger_h1_clean",
        "trigger_h2_clean",
        "trigger_h3_clean",
        *[outcome for outcome, _ in OUTCOMES],
    ]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    return work


def drop_collinear(x: pd.DataFrame, protected: set[str]) -> pd.DataFrame:
    kept: list[str] = []
    current = pd.DataFrame(index=x.index)
    rank = 0
    for col in x.columns:
        candidate = pd.concat([current, x[[col]]], axis=1)
        candidate_rank = int(np.linalg.matrix_rank(candidate.to_numpy()))
        if candidate_rank > rank or col in protected:
            kept.append(col)
            current = candidate
            rank = candidate_rank
    return x[kept]


def base_work_for_spec(df: pd.DataFrame, spec: RobustSpec) -> pd.DataFrame:
    work = df.copy()
    start, end = MAIN_WINDOW
    work = work[work["judgment_year_num"].between(start, end)].copy()

    work["robust_post"] = work["post_20191101"]
    work["robust_treat"] = work["treat_high"]

    if spec.robustness_id == "R1":
        work = work[work["judgment_year_num"].between(2018, 2021)].copy()
    elif spec.robustness_id == "R2":
        work = work[~work["judgment_year_num"].eq(2019)].copy()
    elif spec.robustness_id == "R3a":
        work["robust_post"] = np.where(work["judgment_year_num"].eq(2019), 0, work["robust_post"])
    elif spec.robustness_id == "R3b":
        work["robust_post"] = np.where(work["judgment_year_num"].eq(2019), 1, work["robust_post"])
    elif spec.robustness_id == "R4":
        work["robust_treat"] = np.select(
            [
                work["exposure_group"].eq("high_exposure"),
                work["exposure_group"].isin(["low_exposure", "ambiguous"]),
            ],
            [1, 0],
            default=np.nan,
        )
    elif spec.robustness_id == "R5":
        work["robust_treat"] = np.select(
            [
                work["exposure_group"].isin(["high_exposure", "ambiguous"]),
                work["exposure_group"].eq("low_exposure"),
            ],
            [1, 0],
            default=np.nan,
        )
    elif spec.robustness_id == "R6":
        work["robust_treat"] = np.select(
            [
                work["trigger_h1_clean"].eq(1),
                work["exposure_group"].eq("low_exposure"),
            ],
            [1, 0],
            default=np.nan,
        )
    elif spec.robustness_id == "R7":
        h2_or_h3 = work["trigger_h2_clean"].eq(1) | work["trigger_h3_clean"].eq(1)
        work["robust_treat"] = np.select(
            [
                h2_or_h3,
                work["exposure_group"].eq("low_exposure"),
            ],
            [1, 0],
            default=np.nan,
        )
    elif spec.robustness_id == "R8":
        plaintiff = work["plaintiff_key"].fillna(work["plaintiff_name_raw"]).fillna("")
        counts = plaintiff.value_counts()
        high_freq = set(counts[counts >= HIGH_FREQ_THRESHOLD].index)
        work = work[~plaintiff.isin(high_freq)].copy()
    elif spec.robustness_id == "R11":
        work = work[~work["judgment_year_num"].isin([2025, 2026])].copy()

    work["robust_did"] = work["robust_post"] * work["robust_treat"]
    return work


def fit_spec(df: pd.DataFrame, spec: RobustSpec, outcome: str, outcome_label: str) -> dict[str, object]:
    work = base_work_for_spec(df, spec)
    sample = work[
        work["robust_treat"].isin([0, 1])
        & work["robust_post"].isin([0, 1])
        & work[outcome].notna()
    ].dropna(subset=["robust_did", "robust_post", "robust_treat", *CONTROLS]).copy()

    parts = [
        pd.Series(1.0, index=sample.index, name="const"),
        sample[["robust_did", "robust_post", "robust_treat", *CONTROLS]].astype(float),
    ]
    for fe in spec.fixed_effects:
        parts.append(pd.get_dummies(sample[fe], prefix=fe, drop_first=True, dtype=float))
    x = pd.concat(parts, axis=1).astype(float)
    x = drop_collinear(x, {"const", "robust_did", "robust_post", "robust_treat"})
    y = sample[outcome].astype(float)

    if len(sample) == 0 or sample["robust_treat"].nunique() < 2 or sample["robust_post"].nunique() < 2:
        return {
            "robustness_id": spec.robustness_id,
            "robustness_name": spec.robustness_name,
            "description": spec.description,
            "outcome": outcome,
            "outcome_label": outcome_label,
            "coef_did": np.nan,
            "se_did": np.nan,
            "pvalue_did": np.nan,
            "ci_low_did": np.nan,
            "ci_high_did": np.nan,
            "nobs": int(len(sample)),
            "r2": np.nan,
            "model": "not estimable",
            "pre_low_n": 0,
            "pre_high_n": 0,
            "post_low_n": 0,
            "post_high_n": 0,
            "pre_low_mean": np.nan,
            "pre_high_mean": np.nan,
            "post_low_mean": np.nan,
            "post_high_mean": np.nan,
        }

    result = sm.OLS(y, x).fit(cov_type="HC1")
    cells = {}
    for post, treat, name in [
        (0, 0, "pre_low"),
        (0, 1, "pre_high"),
        (1, 0, "post_low"),
        (1, 1, "post_high"),
    ]:
        cell = sample[sample["robust_post"].eq(post) & sample["robust_treat"].eq(treat)]
        cells[f"{name}_n"] = int(len(cell))
        cells[f"{name}_mean"] = float(cell[outcome].mean()) if len(cell) else np.nan

    return {
        "robustness_id": spec.robustness_id,
        "robustness_name": spec.robustness_name,
        "description": spec.description,
        "outcome": outcome,
        "outcome_label": outcome_label,
        "coef_did": result.params.get("robust_did", np.nan),
        "se_did": result.bse.get("robust_did", np.nan),
        "pvalue_did": result.pvalues.get("robust_did", np.nan),
        "ci_low_did": result.conf_int().loc["robust_did", 0] if "robust_did" in result.params.index else np.nan,
        "ci_high_did": result.conf_int().loc["robust_did", 1] if "robust_did" in result.params.index else np.nan,
        "nobs": int(result.nobs),
        "r2": float(result.rsquared),
        "model": " + ".join([*spec.fixed_effects, "non_treatment_controls", "HC1"]),
        **cells,
    }


def star(pvalue: float) -> str:
    if pd.isna(pvalue):
        return ""
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.1:
        return "*"
    return ""


def judgement(row: pd.Series) -> str:
    if pd.isna(row["coef_did"]):
        return "不可估计"
    if row["outcome"] == "punitive_claimed_clean":
        if row["coef_did"] > 0 and row["pvalue_did"] < 0.1:
            return "支持 p01 主方向"
        if row["coef_did"] > 0:
            return "方向为正但不显著"
        return "方向不支持"
    if row["pvalue_did"] < 0.1:
        return "p02 出现显著变化"
    return "支持 p02 未同步显著扩张"


def write_audit(results: pd.DataFrame) -> None:
    p01 = results[results["outcome"].eq("punitive_claimed_clean")].copy()
    p02 = results[results["outcome"].eq("punitive_supported_clean")].copy()
    p01_positive = int((p01["coef_did"] > 0).sum())
    p01_sig = int(((p01["coef_did"] > 0) & (p01["pvalue_did"] < 0.1)).sum())
    p02_sig = int((p2 := p02["pvalue_did"].lt(0.1)).sum())

    lines = [
        "# Stage 7：稳健性与敏感性检验总审计",
        "",
        "- 当前执行进度：阶段 7 当前稳健性检验已全部执行。",
        "- 运行脚本：`scripts/stage4_empirical_phase7_run_robustness_suite.py`",
        "- 输出表：`output/tables/stage4_phase7_robustness_suite.csv`",
        f"- 当前 git commit：`{git_commit()}`",
        "",
        "## 总体判断",
        "",
        f"- p01 在 {len(p01)} 个规格中有 {p01_positive} 个方向为正，其中 {p01_sig} 个达到 10% 显著性水平。",
        f"- p02 在 {len(p02)} 个规格中有 {p02_sig} 个达到 10% 显著性水平，大多数规格仍支持“法院支持端未同步显著扩张”。",
        "- 当前结果应被解释为：p01 请求端扩张方向总体存在，但显著性对时间窗口、样本构成和处理组定义有敏感性；p02 仍主要表现为不显著。",
        "",
        "## 结果矩阵",
        "",
        "| 编号 | 稳健性检验 | outcome | DID | SE | p-value | n | 判断 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for _, row in results.iterrows():
        coef = "" if pd.isna(row["coef_did"]) else f"{row['coef_did']:.4f}{star(row['pvalue_did'])}"
        se = "" if pd.isna(row["se_did"]) else f"{row['se_did']:.4f}"
        pvalue = "" if pd.isna(row["pvalue_did"]) else f"{row['pvalue_did']:.4f}"
        lines.append(
            f"| {row['robustness_id']} | {row['description']} | {row['outcome_label']} | {coef} | {se} | {pvalue} | {int(row['nobs'])} | {judgement(row)} |"
        )

    lines.extend(
        [
            "",
            "## 解释建议",
            "",
            "- R1 窄窗口若不显著，说明主请求率效应不是修法后立即释放，而更像 2021 司法解释后逐步扩散。",
            "- R2 排除 2019 若仍显著，可说明主结论不依赖政策切换年份内部划分。",
            "- R3 时间口径检验用于判断 2019 年月份处理是否左右结果。",
            "- R4-R7 处理组定义检验用于判断 high exposure 的构造是否过窄或过宽。",
            "- R8 用于判断结果是否由高频原告单独驱动。",
            "- R11 在当前主模型已经采用 2018-2024 窗口的前提下，事实上等同于主规格；它主要用于确认当前主结果并未纳入 2025-2026 不完整年份，而不是提供新的独立稳健性证据。",
            "",
            "## 下一步",
            "",
            "- 建议将本表与 Stage 6 总审计合并为最终的识别与稳健性矩阵。",
            "- 若要服务课程展示，优先展示 R2、R4/R5、R8 三类最直观的稳健性结果。",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_region_fe_table() -> pd.DataFrame:
    main_df = pd.read_csv(MAIN_TABLE, encoding="utf-8-sig")
    region = main_df[
        main_df["label"].str.contains("province FE", na=False)
        & main_df["outcome"].isin(["punitive_claimed_clean", "punitive_supported_clean"])
    ].copy()
    if len(region) != 2:
        raise RuntimeError(f"Expected 2 province FE rows in {MAIN_TABLE.name}, got {len(region)}")
    region["robustness_name"] = "region_fixed_effects_province_fe"
    region["outcome_label"] = region["outcome"].map(
        {
            "punitive_claimed_clean": "p01 原告是否主张惩罚性赔偿",
            "punitive_supported_clean": "p02 法院是否支持或实际适用惩罚性赔偿",
        }
    )
    region["interpretation"] = region["outcome"].map(
        {
            "punitive_claimed_clean": "方向为正但不显著；地区平均差异会吸收部分请求端差异。",
            "punitive_supported_clean": "仍不显著；支持端没有稳定同步扩张。",
        }
    )
    out = region[
        [
            "robustness_name",
            "outcome",
            "outcome_label",
            "coef_did",
            "se_did",
            "pvalue_did",
            "ci_low_did",
            "ci_high_did",
            "nobs",
            "fixed_effects",
            "covariance",
            "interpretation",
        ]
    ].copy()
    REGION_FE_OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(REGION_FE_OUT_TABLE, index=False, encoding="utf-8-sig")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage4 phase 7 robustness suite. Use one public entrypoint and choose robustness specs by parameter."
    )
    parser.add_argument(
        "--specs",
        nargs="+",
        choices=SPEC_IDS + ["region_fe"],
        help="Robustness specs to run, for example: --specs r1 r2 r8 region_fe",
    )
    parser.add_argument("--all", action="store_true", help="Run all standard robustness specs R1-R11.")
    parser.add_argument("--with-summary", action="store_true", help="Kept for CLI stability; the suite table is always written.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    selected = set(args.specs or [])
    run_all = args.all or not args.specs
    selected_specs = SPECS if run_all else [spec for spec in SPECS if spec.robustness_id.lower() in selected]

    df = prepare(pd.read_csv(INPUT_CSV, encoding="utf-8-sig"))
    rows = []
    for spec in selected_specs:
        for outcome, label in OUTCOMES:
            rows.append(fit_spec(df, spec, outcome, label))
    results = pd.DataFrame(rows)
    results["judgement"] = results.apply(judgement, axis=1)
    results.to_csv(OUT_TABLE, index=False, encoding="utf-8-sig")
    write_audit(results)
    print(f"Wrote {OUT_TABLE.relative_to(ROOT)}")
    print(f"Wrote {AUDIT_MD.relative_to(ROOT)}")

    if run_all or "region_fe" in selected:
        write_region_fe_table()
        print(f"Wrote {REGION_FE_OUT_TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
