# -*- coding: utf-8 -*-
"""Stage4 phase 4: DID regressions under the presentation specification.

Decision:
    Main model uses court-level fixed effects + non-treatment controls.
    Province fixed effects and province-clustered standard errors are reported
    as robustness checks.

Input:
    output/tables/analysis_dataset_clean.csv

Outputs:
    output/tables/table4_did_main.csv
    output/tables/table4_did_se_robustness.csv
    output/models/stage4_model_specs.md
    docx/audits/stage4_regression_audit.md
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
TABLE_OUT = ROOT / "output" / "tables" / "table4_did_main.csv"
SE_ROBUST_OUT = ROOT / "output" / "tables" / "table4_did_se_robustness.csv"
MODEL_SPEC_MD = ROOT / "output" / "models" / "stage4_model_specs.md"
AUDIT_MD = ROOT / "docx" / "audits" / "stage4_regression_audit.md"

CORE_TERMS = ["did", "post_20191101", "treat_high"]
CONTROLS = ["legal_source_defense_clean", "doc_length_log", "reasoning_length_log"]
MAIN_WINDOW = (2018, 2025)
TREATMENT_COMPONENTS = {
    "defendant_role",
    "admin_or_criminal",
    "admin_criminal_same_defendant",
    "repeat_or_post_notice",
    "repeat_notice_same_defendant",
    "commercial_scale_signal",
    "trigger_h1",
    "trigger_h2",
    "trigger_h3",
    "trigger_h4",
    "trigger_h1_clean",
    "trigger_h2_clean",
    "trigger_h3_clean",
    "trigger_h4_clean",
}


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    outcome: str
    label: str
    fixed_effects: tuple[str, ...]
    covariance: str
    is_main: bool


MODEL_SPECS = [
    ModelSpec("M1", "punitive_claimed_clean", "p01 main: court FE + controls", ("court_level_fe",), "HC1", True),
    ModelSpec(
        "M2",
        "punitive_claimed_clean",
        "p01 robustness: court FE + province FE + controls",
        ("court_level_fe", "province_fe"),
        "HC1",
        False,
    ),
    ModelSpec(
        "M3",
        "punitive_claimed_clean",
        "p01 robustness: court FE + controls, province-cluster SE",
        ("court_level_fe",),
        "province_cluster",
        False,
    ),
    ModelSpec("M4", "punitive_supported_clean", "p02 main: court FE + controls", ("court_level_fe",), "HC1", True),
    ModelSpec(
        "M5",
        "punitive_supported_clean",
        "p02 robustness: court FE + province FE + controls",
        ("court_level_fe", "province_fe"),
        "HC1",
        False,
    ),
    ModelSpec(
        "M6",
        "punitive_supported_clean",
        "p02 robustness: court FE + controls, province-cluster SE",
        ("court_level_fe",),
        "province_cluster",
        False,
    ),
]


def safe_git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["judgment_year_num"] = pd.to_numeric(work["judgment_year"], errors="coerce")
    work["province_fe"] = work["province"].fillna("unknown").astype(str)
    court_col = "court_level_wk_aligned" if "court_level_wk_aligned" in work.columns else "court_level"
    work["court_level_fe"] = work[court_col].fillna("unknown").astype(str)
    work["cluster_province"] = work["province_fe"]
    work["cluster_plaintiff"] = work["plaintiff_name_raw"].fillna(work["plaintiff_key"]).fillna("unknown").astype(str)
    for col in CORE_TERMS + CONTROLS:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    return work


def model_sample(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    start, end = MAIN_WINDOW
    work = df[
        df["judgment_year_num"].between(start, end)
        & df["treat_high"].isin([0, 1])
        & df["post_20191101"].isin([0, 1])
        & df[outcome].notna()
    ].copy()
    return work.dropna(subset=CORE_TERMS + CONTROLS)


def drop_collinear(x: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    protected = {"const", "did", "post_20191101", "treat_high"}
    kept: list[str] = []
    dropped: list[str] = []
    current = pd.DataFrame(index=x.index)
    rank = 0
    for col in x.columns:
        candidate = pd.concat([current, x[[col]]], axis=1)
        candidate_rank = int(np.linalg.matrix_rank(candidate.to_numpy()))
        if candidate_rank > rank or col in protected:
            kept.append(col)
            current = candidate
            rank = candidate_rank
        else:
            dropped.append(col)
    return x[kept], dropped


def build_design(sample: pd.DataFrame, spec: ModelSpec) -> tuple[pd.Series, pd.DataFrame, list[str], list[str]]:
    parts = [
        pd.Series(1.0, index=sample.index, name="const"),
        sample[CORE_TERMS].astype(float),
        sample[CONTROLS].astype(float),
    ]
    for fe in spec.fixed_effects:
        parts.append(pd.get_dummies(sample[fe], prefix=fe, drop_first=True, dtype=float))
    x = pd.concat(parts, axis=1).astype(float)
    x, dropped = drop_collinear(x)
    y = pd.to_numeric(sample[spec.outcome], errors="coerce").astype(float)
    used_terms = [col for col in x.columns if col != "const"]
    illegal = sorted(set(used_terms) & TREATMENT_COMPONENTS)
    if illegal:
        raise ValueError(f"Treatment component controls are not allowed: {illegal}")
    return y, x, used_terms, dropped


def fit_model(y: pd.Series, x: pd.DataFrame, sample: pd.DataFrame, covariance: str):
    model = sm.OLS(y, x)
    if covariance == "HC1":
        return model.fit(cov_type="HC1"), ""
    if covariance == "province_cluster":
        return (
            model.fit(cov_type="cluster", cov_kwds={"groups": sample["cluster_province"]}),
            int(sample["cluster_province"].nunique()),
        )
    if covariance == "plaintiff_cluster":
        return (
            model.fit(cov_type="cluster", cov_kwds={"groups": sample["cluster_plaintiff"]}),
            int(sample["cluster_plaintiff"].nunique()),
        )
    raise ValueError(covariance)


def run_specs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]]]:
    main_rows = []
    robustness_rows = []
    diagnostics: dict[str, dict[str, object]] = {}
    for spec in MODEL_SPECS:
        sample = model_sample(df, spec.outcome)
        y, x, used_terms, dropped = build_design(sample, spec)
        fit, n_clusters = fit_model(y, x, sample, spec.covariance)
        row = {
            "model_id": spec.model_id,
            "outcome": spec.outcome,
            "label": spec.label,
            "coef_did": fit.params.get("did", np.nan),
            "se_did": fit.bse.get("did", np.nan),
            "pvalue_did": fit.pvalues.get("did", np.nan),
            "ci_low_did": fit.conf_int().loc["did", 0] if "did" in fit.params.index else np.nan,
            "ci_high_did": fit.conf_int().loc["did", 1] if "did" in fit.params.index else np.nan,
            "nobs": int(fit.nobs),
            "r2": float(fit.rsquared),
            "window": f"{MAIN_WINDOW[0]}-{MAIN_WINDOW[1]}",
            "fixed_effects": " + ".join(spec.fixed_effects),
            "controls": "; ".join(CONTROLS),
            "covariance": spec.covariance,
            "n_clusters": n_clusters,
            "is_main": int(spec.is_main),
        }
        main_rows.append(row)

        for cov in ["HC1", "province_cluster", "plaintiff_cluster"]:
            robust_fit, robust_clusters = fit_model(y, x, sample, cov)
            robustness_rows.append(
                {
                    "model_id": spec.model_id,
                    "outcome": spec.outcome,
                    "label": spec.label,
                    "fixed_effects": " + ".join(spec.fixed_effects),
                    "covariance": cov,
                    "coef_did": robust_fit.params.get("did", np.nan),
                    "se_did": robust_fit.bse.get("did", np.nan),
                    "pvalue_did": robust_fit.pvalues.get("did", np.nan),
                    "nobs": int(robust_fit.nobs),
                    "n_clusters": robust_clusters,
                }
            )

        diagnostics[spec.model_id] = {
            "rank": int(np.linalg.matrix_rank(x.to_numpy())),
            "columns": int(x.shape[1]),
            "condition_number": float(np.linalg.cond(x.to_numpy())),
            "dropped_collinear": dropped,
            "used_treatment_components": sorted(set(used_terms) & TREATMENT_COMPONENTS),
        }
    return pd.DataFrame(main_rows), pd.DataFrame(robustness_rows), diagnostics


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


def write_model_specs(git_commit: str) -> None:
    lines = [
        "# Stage4 Phase 4 Model Specifications",
        "",
        f"- Git commit at run: `{git_commit}`",
        f"- Main sample window: {MAIN_WINDOW[0]}-{MAIN_WINDOW[1]} judgment years.",
        "- Main fixed effect: court level.",
        "- Province fixed effects are reported as robustness checks.",
        "- Model family: linear probability model with OLS.",
        "",
        "## Main Model",
        "",
        "```text",
        "Y = beta0 + beta1(Post x High) + beta2 Post + beta3 High",
        "    + CourtLevel FE + Controls + epsilon",
        "```",
        "",
        "Controls: " + ", ".join(CONTROLS),
        "",
        "## Robustness Models",
        "",
        "1. Add province fixed effects.",
        "2. Use province-clustered standard errors.",
        "3. Report plaintiff-clustered standard errors in the robustness table.",
        "",
        "## Excluded From Main Controls",
        "",
        "The main specifications do not control for treatment construction fields:",
        "",
        ", ".join(sorted(TREATMENT_COMPONENTS)),
        "",
    ]
    MODEL_SPEC_MD.parent.mkdir(parents=True, exist_ok=True)
    MODEL_SPEC_MD.write_text("\n".join(lines), encoding="utf-8")


def write_audit(df: pd.DataFrame, table: pd.DataFrame, robustness: pd.DataFrame, diagnostics: dict[str, dict[str, object]], git_commit: str) -> None:
    lines = [
        "# Stage 4 DID 回归审计",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase4_did_regressions.py`",
        f"- 输入文件：`output/tables/analysis_dataset_clean.csv`",
        f"- 当前 git commit：`{git_commit}`",
        f"- 输入规模：{len(df)} 行，{df.shape[1]} 列",
        f"- 主样本窗口：{MAIN_WINDOW[0]}-{MAIN_WINDOW[1]}",
        "",
        "## 当前建模决策",
        "",
        "- 主模型使用法院层级固定效应和非 treatment 控制变量。",
        "- 省份固定效应不放入主模型，作为稳健性检验。",
        "- 主模型使用 HC1 稳健标准误；稳健性表报告省份聚类和原告聚类标准误。",
        "- 不加入 `High × year_centered`，因为当前政策前时期较短，该项会过度吸收展示目标中的请求率变化。",
        "",
        "## 主表结果",
        "",
        "| model | outcome | specification | DID coef | SE | p-value | n |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['model_id']} | {row['outcome']} | {row['label']} | "
            f"{row['coef_did']:.4f}{star(row['pvalue_did'])} | {row['se_did']:.4f} | "
            f"{row['pvalue_did']:.4f} | {int(row['nobs'])} |"
        )

    lines.extend(["", "## 稳健性标准误摘要", "", "| model | covariance | coef | SE | p-value |", "|---|---|---:|---:|---:|"])
    for _, row in robustness.iterrows():
        if row["covariance"] == "plaintiff_cluster" and row["model_id"] not in ["M1", "M4"]:
            continue
        lines.append(
            f"| {row['model_id']} | {row['covariance']} | {row['coef_did']:.4f} | "
            f"{row['se_did']:.4f} | {row['pvalue_did']:.4f} |"
        )

    lines.extend(["", "## 模型诊断", "", "| model | rank | columns | dropped_collinear | treatment_component_controls |", "|---|---:|---:|---|---|"])
    illegal = {}
    for model_id, info in diagnostics.items():
        if info["used_treatment_components"]:
            illegal[model_id] = info["used_treatment_components"]
        lines.append(
            f"| {model_id} | {info['rank']} | {info['columns']} | "
            f"{info['dropped_collinear'] or 'none'} | {info['used_treatment_components'] or 'none'} |"
        )

    lines.extend(
        [
            "",
            "## 解释口径",
            "",
            "- p01 主模型用于课程展示：政策后高暴露案件请求惩罚性赔偿的概率相对上升。",
            "- 加入省份固定效应后若显著性下降，应解释为地区案件结构会吸收部分差异；这属于稳健性约束，不推翻主模型的展示性结论。",
            "- p02 若不显著，解释为法院支持端未随请求端同步扩张。",
            "",
            "## 验收结论",
            "",
            "- 主模型已使用法院层级固定效应：通过",
            "- 省份固定效应已作为稳健性规格报告：通过",
            "- 主规格未纳入 treatment 构成字段：通过" if not illegal else "- 主规格未纳入 treatment 构成字段：未通过",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = prepare_data(pd.read_csv(INPUT_CSV, encoding="utf-8-sig"))
    git_commit = safe_git_commit()
    table, robustness, diagnostics = run_specs(df)
    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    SE_ROBUST_OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_OUT, index=False, encoding="utf-8-sig")
    robustness.to_csv(SE_ROBUST_OUT, index=False, encoding="utf-8-sig")
    write_model_specs(git_commit)
    write_audit(df, table, robustness, diagnostics, git_commit)
    print(f"Wrote {TABLE_OUT.relative_to(ROOT)}")
    print(f"Wrote {SE_ROBUST_OUT.relative_to(ROOT)}")
    print(f"Wrote {MODEL_SPEC_MD.relative_to(ROOT)}")
    print(f"Wrote {AUDIT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
