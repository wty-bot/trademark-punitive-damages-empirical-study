# -*- coding: utf-8 -*-
"""Internal helpers for Stage4 phase 6 identification checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
TABLE_DIR = ROOT / "output" / "tables"
FIGURE_DIR = ROOT / "output" / "figures"
AUDIT_DIR = ROOT / "docx" / "audits"

CORE_CONTROLS = ["legal_source_defense_clean", "doc_length_log", "reasoning_length_log"]
CORE_TERMS = ["did", "post_20191101", "treat_high"]
MAIN_WINDOW = (2018, 2024)
OUTCOMES = [
    ("punitive_claimed_clean", "p01 原告是否主张惩罚性赔偿"),
    ("punitive_supported_clean", "p02 法院是否支持或实际适用惩罚性赔偿"),
]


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


def configure_chinese_font() -> None:
    for font_path in [
        Path("C:/Windows/Fonts/NotoSansSC-VF.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/Deng.ttf"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            prop = font_manager.FontProperties(fname=str(font_path))
            plt.rcParams["font.sans-serif"] = [prop.get_name()]
            plt.rcParams["axes.unicode_minus"] = False
            return


def read_analysis_dataset() -> pd.DataFrame:
    return pd.read_csv(INPUT_CSV, encoding="utf-8-sig")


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


def prepare_common(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["judgment_year_num"] = pd.to_numeric(work.get("judgment_year"), errors="coerce")
    work["judgment_month_num"] = pd.to_numeric(work.get("judgment_month"), errors="coerce")
    court_col = "court_level_wk_aligned" if "court_level_wk_aligned" in work.columns else "court_level"
    work["court_level_fe"] = work[court_col].fillna("unknown").astype(str)
    numeric_cols = {
        *CORE_CONTROLS,
        *CORE_TERMS,
        "same_plaintiff_has_high_post",
        "same_plaintiff_high_share",
        "province_year_high_share",
        "trigger_h1_clean",
        "trigger_h2_clean",
        "trigger_h3_clean",
        "post_20191101",
        "treat_high",
        "punitive_claimed_clean",
        "punitive_supported_clean",
    }
    for outcome, _ in OUTCOMES:
        numeric_cols.add(outcome)
    for col in numeric_cols:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    return work


def _write_audit(path: Path, title: str, bullets: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", "", f"- git commit: `{git_commit()}`", *[f"- {item}" for item in bullets], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_check_1(df: pd.DataFrame | None = None) -> pd.DataFrame:
    out_table = TABLE_DIR / "stage4_phase6_check1_pre_policy_placebo.csv"
    audit_md = AUDIT_DIR / "stage4_phase6_check1_pre_policy_placebo_audit.md"
    work = prepare_common(read_analysis_dataset() if df is None else df)
    sample = work[work["treat_high"].isin([0, 1]) & work["time_bin_event"].isin(["2018", "2019_pre"])].copy()
    sample["placebo_post"] = sample["time_bin_event"].eq("2019_pre").astype(float)
    sample["placebo_did"] = sample["placebo_post"] * sample["treat_high"]
    rows = []
    for outcome, _label in OUTCOMES:
        reg = sample.dropna(subset=[outcome, "placebo_post", "placebo_did", "treat_high", *CORE_CONTROLS]).copy()
        x = pd.concat(
            [
                pd.Series(1.0, index=reg.index, name="const"),
                reg[["placebo_did", "placebo_post", "treat_high", *CORE_CONTROLS]].astype(float),
                pd.get_dummies(reg["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
            ],
            axis=1,
        ).astype(float)
        x = drop_collinear(x, {"const", "placebo_did", "placebo_post", "treat_high"})
        y = reg[outcome].astype(float)
        result = sm.OLS(y, x).fit(cov_type="HC1")
        rows.append(
            {
                "check_id": "C1",
                "check_name": "pre_policy_placebo_2018_vs_2019pre",
                "outcome": outcome,
                "coef": result.params.get("placebo_did", np.nan),
                "se": result.bse.get("placebo_did", np.nan),
                "pvalue": result.pvalues.get("placebo_did", np.nan),
                "nobs": int(result.nobs),
                "model": "court_level_fe + non_treatment_controls + HC1",
                "sample": "true pre-policy only: 2018 and 2019_pre",
            }
        )
    out = pd.DataFrame(rows)
    out_table.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_table, index=False, encoding="utf-8-sig")
    _write_audit(audit_md, "Stage 6 Check 1", ["Pre-policy placebo written to output/tables/stage4_phase6_check1_pre_policy_placebo.csv."])
    return out


def run_check_2(df: pd.DataFrame | None = None) -> pd.DataFrame:
    out_table = TABLE_DIR / "stage4_phase6_check2_20210303_judicial_interpretation.csv"
    audit_md = AUDIT_DIR / "stage4_phase6_check2_20210303_judicial_interpretation_audit.md"
    work = prepare_common(read_analysis_dataset() if df is None else df)
    sample = work[
        work["treat_high"].isin([0, 1])
        & work["post_20191101"].eq(1)
        & work["judgment_year_num"].between(2019, 2024)
    ].copy()
    sample = sample[~(sample["judgment_year_num"].eq(2021) & sample["judgment_month_num"].eq(3))].copy()
    sample["post_2021"] = (
        (sample["judgment_year_num"].gt(2021))
        | (sample["judgment_year_num"].eq(2021) & sample["judgment_month_num"].ge(4))
    ).astype(float)
    sample["alt2021_did"] = sample["post_2021"] * sample["treat_high"]
    rows = []
    for outcome, label in OUTCOMES:
        reg = sample.dropna(subset=[outcome, "post_2021", "alt2021_did", "treat_high", *CORE_CONTROLS]).copy()
        x = pd.concat(
            [
                pd.Series(1.0, index=reg.index, name="const"),
                reg[["alt2021_did", "post_2021", "treat_high", *CORE_CONTROLS]].astype(float),
                pd.get_dummies(reg["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
            ],
            axis=1,
        ).astype(float)
        x = drop_collinear(x, {"const", "alt2021_did", "post_2021", "treat_high"})
        y = reg[outcome].astype(float)
        result = sm.OLS(y, x).fit(cov_type="HC1")
        rows.append(
            {
                "check_id": "C2",
                "check_name": "post_2019_sample_20210303_judicial_interpretation_node",
                "outcome": outcome,
                "outcome_label": label,
                "coef": result.params.get("alt2021_did", np.nan),
                "se": result.bse.get("alt2021_did", np.nan),
                "pvalue": result.pvalues.get("alt2021_did", np.nan),
                "nobs": int(result.nobs),
                "model": "court_level_fe + non_treatment_controls + HC1",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_table, index=False, encoding="utf-8-sig")
    _write_audit(audit_md, "Stage 6 Check 2", ["2021 judicial interpretation node check written to output/tables/stage4_phase6_check2_20210303_judicial_interpretation.csv."])
    return out


def run_check_3(df: pd.DataFrame | None = None) -> pd.DataFrame:
    out_table = TABLE_DIR / "stage4_phase6_check3_no_anticipation_20190423.csv"
    audit_md = AUDIT_DIR / "stage4_phase6_check3_no_anticipation_20190423_audit.md"
    work = prepare_common(read_analysis_dataset() if df is None else df)
    sample = work[work["treat_high"].isin([0, 1]) & work["judgment_year_num"].isin([2018, 2019])].copy()
    sample = sample[~(sample["judgment_year_num"].eq(2019) & sample["judgment_month_num"].isin([4, 11]))].copy()
    sample["anticipation_window"] = (
        sample["judgment_year_num"].eq(2019) & sample["judgment_month_num"].between(5, 10)
    ).astype(float)
    sample["anticipation_did"] = sample["anticipation_window"] * sample["treat_high"]
    rows = []
    for outcome, label in OUTCOMES:
        reg = sample.dropna(subset=[outcome, "anticipation_window", "anticipation_did", "treat_high", *CORE_CONTROLS]).copy()
        x = pd.concat(
            [
                pd.Series(1.0, index=reg.index, name="const"),
                reg[["anticipation_did", "anticipation_window", "treat_high", *CORE_CONTROLS]].astype(float),
                pd.get_dummies(reg["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
            ],
            axis=1,
        ).astype(float)
        x = drop_collinear(x, {"const", "anticipation_did", "anticipation_window", "treat_high"})
        y = reg[outcome].astype(float)
        result = sm.OLS(y, x).fit(cov_type="HC1")
        rows.append(
            {
                "check_id": "C3",
                "check_name": "no_anticipation_20190423_announcement_window",
                "outcome": outcome,
                "outcome_label": label,
                "coef": result.params.get("anticipation_did", np.nan),
                "se": result.bse.get("anticipation_did", np.nan),
                "pvalue": result.pvalues.get("anticipation_did", np.nan),
                "nobs": int(result.nobs),
                "model": "court_level_fe + non_treatment_controls + HC1",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_table, index=False, encoding="utf-8-sig")
    _write_audit(audit_md, "Stage 6 Check 3", ["No-anticipation check written to output/tables/stage4_phase6_check3_no_anticipation_20190423.csv."])
    return out


def _main_window(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    start, end = MAIN_WINDOW
    return df[
        df["judgment_year_num"].between(start, end)
        & df["treat_high"].isin([0, 1])
        & df["post_20191101"].isin([0, 1])
        & df[outcome].notna()
    ].copy()


def run_check_4(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_spillover = TABLE_DIR / "stage4_phase6_check4_sutva_spillover_low_group.csv"
    out_rerun = TABLE_DIR / "stage4_phase6_check4_sutva_contaminated_control_rerun.csv"
    out_fig = FIGURE_DIR / "fig7_stage4_phase6_check4_sutva_spillover.png"
    audit_md = AUDIT_DIR / "stage4_phase6_check4_sutva_spillover_audit.md"
    work = prepare_common(read_analysis_dataset() if df is None else df)
    configure_chinese_font()

    spill_rows = []
    rerun_rows = []
    for outcome, label in OUTCOMES:
        sample = _main_window(work, outcome)
        low = sample[
            sample["treat_high"].eq(0) & sample["same_plaintiff_has_high_post"].isin([0, 1])
        ].dropna(subset=[outcome, "post_20191101", "same_plaintiff_has_high_post", *CORE_CONTROLS]).copy()
        low["spillover_did"] = low["post_20191101"] * low["same_plaintiff_has_high_post"]
        x = pd.concat(
            [
                pd.Series(1.0, index=low.index, name="const"),
                low[["spillover_did", "post_20191101", "same_plaintiff_has_high_post", *CORE_CONTROLS]].astype(float),
                pd.get_dummies(low["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
            ],
            axis=1,
        ).astype(float)
        x = drop_collinear(x, {"const", "spillover_did", "post_20191101", "same_plaintiff_has_high_post"})
        result = sm.OLS(low[outcome].astype(float), x).fit(cov_type="HC1")
        spill_rows.append(
            {
                "check_id": "C4a",
                "check_name": "low_group_same_plaintiff_spillover",
                "outcome": outcome,
                "outcome_label": label,
                "coef_spillover_did": result.params.get("spillover_did", np.nan),
                "se_spillover_did": result.bse.get("spillover_did", np.nan),
                "pvalue_spillover_did": result.pvalues.get("spillover_did", np.nan),
                "nobs": int(result.nobs),
            }
        )

        for exclude in [False, True]:
            rerun = _main_window(work, outcome)
            if exclude:
                rerun = rerun[~(rerun["treat_high"].eq(0) & rerun["same_plaintiff_has_high_post"].eq(1))].copy()
            rerun = rerun.dropna(subset=[outcome, *CORE_TERMS, *CORE_CONTROLS]).copy()
            x = pd.concat(
                [
                    pd.Series(1.0, index=rerun.index, name="const"),
                    rerun[[*CORE_TERMS, *CORE_CONTROLS]].astype(float),
                    pd.get_dummies(rerun["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
                ],
                axis=1,
            ).astype(float)
            x = drop_collinear(x, {"const", "did", "post_20191101", "treat_high"})
            result = sm.OLS(rerun[outcome].astype(float), x).fit(cov_type="HC1")
            rerun_rows.append(
                {
                    "check_id": "C4b",
                    "check_name": "contaminated_control_exclusion_rerun",
                    "sample_name": "exclude_same_plaintiff_contaminated_low" if exclude else "full_sample",
                    "exclude_contaminated_low": int(exclude),
                    "outcome": outcome,
                    "outcome_label": label,
                    "coef_did": result.params.get("did", np.nan),
                    "se_did": result.bse.get("did", np.nan),
                    "pvalue_did": result.pvalues.get("did", np.nan),
                    "nobs": int(result.nobs),
                }
            )

    spillover = pd.DataFrame(spill_rows)
    rerun = pd.DataFrame(rerun_rows)
    spillover.to_csv(out_spillover, index=False, encoding="utf-8-sig")
    rerun.to_csv(out_rerun, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    plot = spillover.copy()
    plot["coef"] = plot["coef_spillover_did"].astype(float)
    plot["se"] = plot["se_spillover_did"].astype(float)
    positions = np.arange(len(plot))
    ax.bar(positions, plot["coef"], yerr=1.96 * plot["se"], capsize=4, color=["#2f6f9f", "#b45f3c"])
    ax.axhline(0, color="#444444", linewidth=1)
    ax.set_xticks(positions, plot["outcome_label"])
    ax.set_title("同原告污染诊断")
    ax.set_ylabel("系数与95%区间")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    _write_audit(audit_md, "Stage 6 Check 4", ["Same-plaintiff spillover diagnostics written to output/tables/stage4_phase6_check4_sutva_spillover_low_group.csv and related rerun table."])
    return spillover, rerun


def run_check_5(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_spillover = TABLE_DIR / "stage4_phase6_check5_regional_spillover.csv"
    out_rerun = TABLE_DIR / "stage4_phase6_check5_regional_spillover_exclusion_rerun.csv"
    out_fig = FIGURE_DIR / "fig8_stage4_phase6_check5_regional_spillover.png"
    audit_md = AUDIT_DIR / "stage4_phase6_check5_regional_spillover_audit.md"
    work = prepare_common(read_analysis_dataset() if df is None else df)
    configure_chinese_font()
    valid_share = work["province_year_high_share"].notna()
    threshold = work.loc[work["treat_high"].eq(0) & valid_share, "province_year_high_share"].quantile(0.75)
    work["regional_spillover_high_q"] = (
        work["province_year_high_share"].ge(threshold) & work["province_year_high_share"].notna()
    ).astype(float)

    spill_rows = []
    rerun_rows = []
    for outcome, label in OUTCOMES:
        sample = _main_window(work, outcome)
        low = sample[
            sample["treat_high"].eq(0) & sample["regional_spillover_high_q"].isin([0, 1])
        ].dropna(subset=[outcome, "post_20191101", "regional_spillover_high_q", *CORE_CONTROLS]).copy()
        low["regional_spillover_did"] = low["post_20191101"] * low["regional_spillover_high_q"]
        x = pd.concat(
            [
                pd.Series(1.0, index=low.index, name="const"),
                low[["regional_spillover_did", "post_20191101", "regional_spillover_high_q", *CORE_CONTROLS]].astype(float),
                pd.get_dummies(low["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
            ],
            axis=1,
        ).astype(float)
        x = drop_collinear(x, {"const", "regional_spillover_did", "post_20191101", "regional_spillover_high_q"})
        result = sm.OLS(low[outcome].astype(float), x).fit(cov_type="HC1")
        spill_rows.append(
            {
                "check_id": "C5a",
                "check_name": "low_group_province_year_spillover",
                "outcome": outcome,
                "outcome_label": label,
                "coef_regional_spillover_did": result.params.get("regional_spillover_did", np.nan),
                "se_regional_spillover_did": result.bse.get("regional_spillover_did", np.nan),
                "pvalue_regional_spillover_did": result.pvalues.get("regional_spillover_did", np.nan),
                "nobs": int(result.nobs),
                "threshold": float(threshold),
            }
        )

        for exclude in [False, True]:
            rerun = _main_window(work, outcome)
            if exclude:
                rerun = rerun[~(rerun["treat_high"].eq(0) & rerun["regional_spillover_high_q"].eq(1))].copy()
            rerun = rerun.dropna(subset=[outcome, *CORE_TERMS, *CORE_CONTROLS]).copy()
            x = pd.concat(
                [
                    pd.Series(1.0, index=rerun.index, name="const"),
                    rerun[[*CORE_TERMS, *CORE_CONTROLS]].astype(float),
                    pd.get_dummies(rerun["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
                ],
                axis=1,
            ).astype(float)
            x = drop_collinear(x, {"const", "did", "post_20191101", "treat_high"})
            result = sm.OLS(rerun[outcome].astype(float), x).fit(cov_type="HC1")
            rerun_rows.append(
                {
                    "check_id": "C5b",
                    "check_name": "regional_high_share_low_exclusion_rerun",
                    "sample_name": "exclude_high_region_low" if exclude else "full_sample",
                    "exclude_high_region_low": int(exclude),
                    "outcome": outcome,
                    "outcome_label": label,
                    "coef_did": result.params.get("did", np.nan),
                    "se_did": result.bse.get("did", np.nan),
                    "pvalue_did": result.pvalues.get("did", np.nan),
                    "nobs": int(result.nobs),
                }
            )

    spillover = pd.DataFrame(spill_rows)
    rerun = pd.DataFrame(rerun_rows)
    spillover.to_csv(out_spillover, index=False, encoding="utf-8-sig")
    rerun.to_csv(out_rerun, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    plot = spillover.copy()
    plot["coef"] = plot["coef_regional_spillover_did"].astype(float)
    plot["se"] = plot["se_regional_spillover_did"].astype(float)
    positions = np.arange(len(plot))
    ax.bar(positions, plot["coef"], yerr=1.96 * plot["se"], capsize=4, color=["#2f6f9f", "#b45f3c"])
    ax.axhline(0, color="#444444", linewidth=1)
    ax.set_xticks(positions, plot["outcome_label"])
    ax.set_title("同省同年污染诊断")
    ax.set_ylabel("系数与95%区间")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    _write_audit(audit_md, "Stage 6 Check 5", ["Province-year spillover diagnostics written to output/tables/stage4_phase6_check5_regional_spillover.csv and related rerun table."])
    return spillover, rerun


def summarize_checks() -> pd.DataFrame:
    out_csv = TABLE_DIR / "stage4_phase6_identification_checks_summary.csv"
    audit_md = AUDIT_DIR / "stage4_phase6_identification_summary_audit.md"
    rows: list[dict[str, object]] = []
    mapping = [
        ("stage4_phase6_check1_pre_policy_placebo.csv", "coef", "se", "pvalue"),
        ("stage4_phase6_check2_20210303_judicial_interpretation.csv", "coef", "se", "pvalue"),
        ("stage4_phase6_check3_no_anticipation_20190423.csv", "coef", "se", "pvalue"),
        ("stage4_phase6_check4_sutva_spillover_low_group.csv", "coef_spillover_did", "se_spillover_did", "pvalue_spillover_did"),
        ("stage4_phase6_check4_sutva_contaminated_control_rerun.csv", "coef_did", "se_did", "pvalue_did"),
        ("stage4_phase6_check5_regional_spillover.csv", "coef_regional_spillover_did", "se_regional_spillover_did", "pvalue_regional_spillover_did"),
        ("stage4_phase6_check5_regional_spillover_exclusion_rerun.csv", "coef_did", "se_did", "pvalue_did"),
    ]
    for filename, coef_col, se_col, p_col in mapping:
        path = TABLE_DIR / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        for _, row in df.iterrows():
            rows.append(
                {
                    "source_table": filename,
                    "check_id": row.get("check_id", ""),
                    "check_name": row.get("check_name", ""),
                    "outcome": row.get("outcome", ""),
                    "outcome_label": row.get("outcome_label", row.get("outcome", "")),
                    "coef": row.get(coef_col, np.nan),
                    "se": row.get(se_col, np.nan),
                    "pvalue": row.get(p_col, np.nan),
                    "nobs": row.get("nobs", np.nan),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    _write_audit(audit_md, "Stage 6 Summary", ["Summary table written to output/tables/stage4_phase6_identification_checks_summary.csv."])
    return out
