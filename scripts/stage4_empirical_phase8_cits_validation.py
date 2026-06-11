# -*- coding: utf-8 -*-
"""Stage4 phase 8: controlled interrupted time-series validation.

This phase is a supplementary validation, not a replacement for the main DID
design. It aggregates the clean national sample to high/low exposure quarterly
series and estimates segmented CITS models around 2019Q4.

Inputs:
    output/tables/analysis_dataset_clean.csv
    output/tables/table5c_amount_cleaned.csv

Outputs:
    output/tables/stage4_phase8_cits_quarterly_series.csv
    output/tables/stage4_phase8_cits_regression_results.csv
    output/tables/stage4_phase8_cits_method_comparison.csv
    output/figures/fig_stage4_phase8_cits_p01_request_rate.png
    output/figures/fig_stage4_phase8_cits_p02_support_rate.png
    output/figures/fig_stage4_phase8_cits_p03_damage_intensity.png
    output/figures/fig_stage4_phase8_cits_p04_gatekeeping_rate.png
    docx/audits/stage4_phase8_cits_validation_audit.md
"""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
AMOUNT_CSV = ROOT / "output" / "tables" / "table5c_amount_cleaned.csv"

SERIES_OUT = ROOT / "output" / "tables" / "stage4_phase8_cits_quarterly_series.csv"
RESULTS_OUT = ROOT / "output" / "tables" / "stage4_phase8_cits_regression_results.csv"
METHOD_OUT = ROOT / "output" / "tables" / "stage4_phase8_cits_method_comparison.csv"
REINFORCEMENT_OUT = ROOT / "output" / "tables" / "stage4_phase8_cits_2021_reinforcement_check.csv"
AUDIT_MD = ROOT / "docx" / "audits" / "stage4_phase8_cits_validation_audit.md"
REINFORCEMENT_AUDIT_MD = ROOT / "docx" / "audits" / "stage4_phase8_cits_2021_reinforcement_check_audit.md"
FIGURE_DIR = ROOT / "output" / "figures"

FIGURES = {
    "p01_request_rate": FIGURE_DIR / "fig_stage4_phase8_cits_p01_request_rate.png",
    "p02_support_rate": FIGURE_DIR / "fig_stage4_phase8_cits_p02_support_rate.png",
    "p03_damage_intensity": FIGURE_DIR / "fig_stage4_phase8_cits_p03_damage_intensity.png",
    "p04_gatekeeping_rate": FIGURE_DIR / "fig_stage4_phase8_cits_p04_gatekeeping_rate.png",
}

MAIN_WINDOW = (2018, 2025)
POLICY_YEAR = 2019
POLICY_QUARTER = 4
HAC_LAG_QUARTERLY = 2
MIN_CELL_N = 20


@dataclass(frozen=True)
class OutcomeSpec:
    outcome: str
    label: str
    value_col: str
    denom_col: str
    numerator_col: str | None
    y_label: str
    interpretation_focus: str


OUTCOMES = [
    OutcomeSpec(
        "p01_request_rate",
        "p01 request rate",
        "p01_request_rate",
        "p01_denom",
        "p01_numerator",
        "Rate",
        "request-side expansion",
    ),
    OutcomeSpec(
        "p02_support_rate",
        "p02 support rate",
        "p02_support_rate",
        "p02_denom",
        "p02_numerator",
        "Rate",
        "court support response",
    ),
    OutcomeSpec(
        "p02_conditional_support_rate",
        "p02 conditional support rate among requested cases",
        "p02_conditional_support_rate",
        "p02_conditional_denom",
        "p02_conditional_numerator",
        "Rate",
        "support among requested cases",
    ),
    OutcomeSpec(
        "p03_damage_intensity",
        "p03 mean log awarded total amount",
        "p03_damage_intensity",
        "p03_denom",
        None,
        "Mean log(1 + awarded total)",
        "damage intensity",
    ),
    OutcomeSpec(
        "p04_gatekeeping_rate",
        "p04 gatekeeping reason rate among requested but unsupported cases",
        "p04_gatekeeping_rate",
        "p04_denom",
        "p04_numerator",
        "Rate",
        "proof and calculation gatekeeping",
    ),
]
REINFORCEMENT_SPECS = [
    {
        "node_spec": "strict_2021q2_post_exclude_2021q1",
        "policy_index": 14,
        "policy_label": "2021Q2 post; 2021Q1 excluded",
        "excluded_quarters": {"2021Q1"},
        "interpretation": "preferred strict quarterly proxy for 2021-03-03 because the exact day is masked",
    },
    {
        "node_spec": "wide_2021q1_post",
        "policy_index": 13,
        "policy_label": "2021Q1 post; no transition quarter excluded",
        "excluded_quarters": set(),
        "interpretation": "wide sensitivity proxy that treats the whole quarter containing 2021-03-03 as post",
    },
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


def fmt(value: object, digits: int = 4) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.{digits}f}"


def load_base_data() -> pd.DataFrame:
    base = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    if AMOUNT_CSV.exists():
        amount_cols = [
            "record_key",
            "awarded_total_amount_num",
            "log_awarded_total",
            "supported_punitive_amount_num",
            "supported_punitive_multiplier_num",
        ]
        amount = pd.read_csv(AMOUNT_CSV, encoding="utf-8-sig", usecols=lambda col: col in amount_cols)
        overlap = [col for col in amount.columns if col != "record_key" and col in base.columns]
        base = base.drop(columns=overlap).merge(amount, on="record_key", how="left")
    return base


def prepare_case_level(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    numeric_cols = [
        "judgment_year",
        "judgment_month",
        "treat_high",
        "punitive_claimed_clean",
        "punitive_supported_clean",
        "proof_difficulty_gate_clean",
        "calculation_base_found_clean",
        "court_shifted_to_statutory_damages_clean",
        "awarded_total_amount_num",
        "log_awarded_total",
    ]
    for col in numeric_cols:
        if col not in work.columns:
            work[col] = np.nan
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work[
        work["judgment_year"].between(MAIN_WINDOW[0], MAIN_WINDOW[1])
        & work["judgment_month"].between(1, 12)
        & work["treat_high"].isin([0, 1])
    ].copy()

    work["year"] = work["judgment_year"].astype(int)
    work["quarter"] = np.ceil(work["judgment_month"] / 3).astype(int)
    work["quarter_id"] = work["year"].astype(str) + "Q" + work["quarter"].astype(str)
    work["time_index"] = (work["year"] - MAIN_WINDOW[0]) * 4 + work["quarter"]
    policy_index = (POLICY_YEAR - MAIN_WINDOW[0]) * 4 + POLICY_QUARTER
    work["post_2019q4"] = (work["time_index"] >= policy_index).astype(int)
    work["time_after_2019q4"] = np.maximum(0, work["time_index"] - policy_index + 1)
    work["high_exposure"] = work["treat_high"].astype(int)

    if "log_awarded_total" not in work or work["log_awarded_total"].isna().all():
        work["log_awarded_total"] = np.log1p(work["awarded_total_amount_num"])

    claimed = work["punitive_claimed_clean"].eq(1)
    supported = work["punitive_supported_clean"].eq(1)
    unsupported_claim = claimed & ~supported
    gate_components = [
        work["proof_difficulty_gate_clean"].eq(1),
        work["calculation_base_found_clean"].eq(0),
        work["court_shifted_to_statutory_damages_clean"].eq(1),
    ]
    work["p04_gatekeeping_flag"] = np.select(
        [unsupported_claim & (gate_components[0] | gate_components[1] | gate_components[2]), unsupported_claim],
        [1.0, 0.0],
        default=np.nan,
    )
    return work


def complete_quarter_grid() -> pd.DataFrame:
    rows = []
    policy_index = (POLICY_YEAR - MAIN_WINDOW[0]) * 4 + POLICY_QUARTER
    for year in range(MAIN_WINDOW[0], MAIN_WINDOW[1] + 1):
        for quarter in range(1, 5):
            time_index = (year - MAIN_WINDOW[0]) * 4 + quarter
            for high in [0, 1]:
                rows.append(
                    {
                        "year": year,
                        "quarter": quarter,
                        "quarter_id": f"{year}Q{quarter}",
                        "time_index": time_index,
                        "post_2019q4": int(time_index >= policy_index),
                        "time_after_2019q4": max(0, time_index - policy_index + 1),
                        "high_exposure": high,
                    }
                )
    return pd.DataFrame(rows)


def aggregate_quarterly(work: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["year", "quarter", "quarter_id", "time_index", "post_2019q4", "time_after_2019q4", "high_exposure"]
    rows = []
    for keys, group in work.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        p01 = group["punitive_claimed_clean"].dropna()
        p02 = group["punitive_supported_clean"].dropna()
        requested = group[group["punitive_claimed_clean"].eq(1)]
        cond = requested["punitive_supported_clean"].dropna()
        p03 = group["log_awarded_total"].replace([np.inf, -np.inf], np.nan).dropna()
        p04 = group["p04_gatekeeping_flag"].dropna()

        row.update(
            {
                "case_n": int(len(group)),
                "p01_denom": int(len(p01)),
                "p01_numerator": int(p01.sum()) if len(p01) else 0,
                "p01_request_rate": float(p01.mean()) if len(p01) else np.nan,
                "p02_denom": int(len(p02)),
                "p02_numerator": int(p02.sum()) if len(p02) else 0,
                "p02_support_rate": float(p02.mean()) if len(p02) else np.nan,
                "p02_conditional_denom": int(len(cond)),
                "p02_conditional_numerator": int(cond.sum()) if len(cond) else 0,
                "p02_conditional_support_rate": float(cond.mean()) if len(cond) else np.nan,
                "p03_denom": int(len(p03)),
                "p03_damage_intensity": float(p03.mean()) if len(p03) else np.nan,
                "p03_damage_intensity_raw_metric": "mean_log1p_awarded_total_amount",
                "p04_denom": int(len(p04)),
                "p04_numerator": int(p04.sum()) if len(p04) else 0,
                "p04_gatekeeping_rate": float(p04.mean()) if len(p04) else np.nan,
            }
        )
        rows.append(row)

    series = complete_quarter_grid().merge(pd.DataFrame(rows), on=group_cols, how="left")
    fill_zero_cols = [
        "case_n",
        "p01_denom",
        "p01_numerator",
        "p02_denom",
        "p02_numerator",
        "p02_conditional_denom",
        "p02_conditional_numerator",
        "p03_denom",
        "p04_denom",
        "p04_numerator",
    ]
    for col in fill_zero_cols:
        series[col] = series[col].fillna(0).astype(int)
    series["p03_damage_intensity_raw_metric"] = series["p03_damage_intensity_raw_metric"].fillna(
        "mean_log1p_awarded_total_amount"
    )
    for spec in OUTCOMES:
        series[f"{spec.outcome}_small_cell"] = (series[spec.denom_col] < MIN_CELL_N).astype(int)
    return series.sort_values(["time_index", "high_exposure"]).reset_index(drop=True)


def cits_design(sample: pd.DataFrame) -> pd.DataFrame:
    high = sample["high_exposure"].astype(float)
    time = sample["time_index"].astype(float)
    post = sample["post_2019q4"].astype(float)
    after = sample["time_after_2019q4"].astype(float)
    return pd.DataFrame(
        {
            "const": 1.0,
            "time_index": time,
            "post_2019q4": post,
            "time_after_2019q4": after,
            "high_exposure": high,
            "high_x_time": high * time,
            "high_x_post": high * post,
            "high_x_time_after": high * after,
        },
        index=sample.index,
    )


def prais_winsten_fit(y: pd.Series, x: pd.DataFrame):
    ols = sm.OLS(y, x).fit()
    resid = ols.resid.to_numpy()
    if len(resid) < 3:
        return ols, 0.0
    denom = float(np.dot(resid[:-1], resid[:-1]))
    rho = float(np.dot(resid[1:], resid[:-1]) / denom) if denom else 0.0
    rho = max(min(rho, 0.95), -0.95)

    y_values = y.to_numpy(dtype=float)
    x_values = x.to_numpy(dtype=float)
    y_t = y_values.copy()
    x_t = x_values.copy()
    first_scale = math.sqrt(max(1 - rho**2, 0.000001))
    y_t[0] = first_scale * y_values[0]
    x_t[0, :] = first_scale * x_values[0, :]
    for i in range(1, len(y_values)):
        y_t[i] = y_values[i] - rho * y_values[i - 1]
        x_t[i, :] = x_values[i, :] - rho * x_values[i - 1, :]
    y_transformed = pd.Series(y_t, name=y.name, index=y.index)
    x_transformed = pd.DataFrame(x_t, columns=x.columns, index=x.index)
    fit = sm.OLS(y_transformed, x_transformed).fit()
    return fit, rho


def fit_outcome(series: pd.DataFrame, spec: OutcomeSpec) -> list[dict[str, object]]:
    sample = series[series[spec.value_col].notna()].copy()
    sample = sample.sort_values(["high_exposure", "time_index"]).reset_index(drop=True)
    if len(sample) < 10 or sample["high_exposure"].nunique() < 2 or sample["post_2019q4"].nunique() < 2:
        return []

    y = sample[spec.value_col].astype(float)
    x = cits_design(sample).astype(float)
    rows = []

    methods = []
    methods.append(("OLS", sm.OLS(y, x).fit(), "ordinary_ols", np.nan))
    methods.append(
        (
            "Newey-West HAC",
            sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAG_QUARTERLY}),
            f"newey_west_hac_lag_{HAC_LAG_QUARTERLY}",
            np.nan,
        )
    )
    pw_fit, rho = prais_winsten_fit(y, x)
    methods.append(("Prais-Winsten AR(1)", pw_fit, "prais_winsten_ar1", rho))

    for method_name, fit, method_id, rho_value in methods:
        conf = fit.conf_int()
        for term, term_label in [
            ("high_x_post", "extra level change for high exposure after 2019Q4"),
            ("high_x_time_after", "extra slope change for high exposure after 2019Q4"),
        ]:
            rows.append(
                {
                    "outcome": spec.outcome,
                    "outcome_label": spec.label,
                    "method": method_id,
                    "method_label": method_name,
                    "term": term,
                    "term_label": term_label,
                    "coef": float(fit.params.get(term, np.nan)),
                    "se": float(fit.bse.get(term, np.nan)),
                    "pvalue": float(fit.pvalues.get(term, np.nan)),
                    "ci_low": float(conf.loc[term, 0]) if term in conf.index else np.nan,
                    "ci_high": float(conf.loc[term, 1]) if term in conf.index else np.nan,
                    "nobs": int(fit.nobs),
                    "r2": float(getattr(fit, "rsquared", np.nan)),
                    "rho_ar1": rho_value,
                    "window": f"{MAIN_WINDOW[0]}-{MAIN_WINDOW[1]}",
                    "time_granularity": "quarter",
                    "policy_node": "2019Q4",
                    "denominator_total": int(sample[spec.denom_col].sum()),
                    "small_cell_count": int(sample[f"{spec.outcome}_small_cell"].sum()),
                }
            )
    return rows


def fitted_lines(series: pd.DataFrame, spec: OutcomeSpec) -> pd.DataFrame:
    sample = series[series[spec.value_col].notna()].copy()
    sample = sample.sort_values(["high_exposure", "time_index"]).reset_index(drop=True)
    y = sample[spec.value_col].astype(float)
    x = cits_design(sample).astype(float)
    fit = sm.OLS(y, x).fit()
    sample["fitted"] = fit.predict(x)
    return sample


def plot_outcome(series: pd.DataFrame, spec: OutcomeSpec, out_path: Path) -> None:
    work = fitted_lines(series, spec)
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=160)
    colors = {0: "#517699", 1: "#b45f3c"}
    labels = {0: "Low exposure", 1: "High exposure"}
    markers = {0: "s", 1: "o"}

    for high in [0, 1]:
        sub = work[work["high_exposure"].eq(high)].sort_values("time_index")
        ax.plot(
            sub["time_index"],
            sub[spec.value_col],
            marker=markers[high],
            linewidth=1.8,
            color=colors[high],
            label=f"{labels[high]} observed",
        )
        ax.plot(
            sub["time_index"],
            sub["fitted"],
            linestyle="--",
            linewidth=1.6,
            color=colors[high],
            alpha=0.8,
            label=f"{labels[high]} fitted",
        )
        for _, row in sub.iterrows():
            if row[f"{spec.outcome}_small_cell"] == 1 and pd.notna(row[spec.value_col]):
                ax.scatter(row["time_index"], row[spec.value_col], s=95, facecolors="none", edgecolors=colors[high])

    policy_index = (POLICY_YEAR - MAIN_WINDOW[0]) * 4 + POLICY_QUARTER
    ax.axvline(policy_index - 0.5, color="#333333", linestyle=":", linewidth=1.4, label="Policy: 2019Q4")
    tick_source = work[["time_index", "quarter_id"]].drop_duplicates().sort_values("time_index")
    tick_source = tick_source[tick_source["quarter_id"].str.endswith("Q1") | tick_source["quarter_id"].eq("2019Q4")]
    ax.set_xticks(tick_source["time_index"])
    ax.set_xticklabels(tick_source["quarter_id"], rotation=35, ha="right")
    ax.set_title(f"Stage4 Phase8 CITS: {spec.label}")
    ax.set_xlabel("Quarter")
    ax.set_ylabel(spec.y_label)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def method_comparison(results: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["outcome", "outcome_label", "term", "term_label"]
    rows = []
    for keys, group in results.groupby(key_cols):
        row = dict(zip(key_cols, keys))
        for method in ["ordinary_ols", "newey_west_hac_lag_2", "prais_winsten_ar1"]:
            method_row = group[group["method"].eq(method)]
            if len(method_row):
                first = method_row.iloc[0]
                row[f"{method}_coef"] = first["coef"]
                row[f"{method}_pvalue"] = first["pvalue"]
                row[f"{method}_se"] = first["se"]
            else:
                row[f"{method}_coef"] = np.nan
                row[f"{method}_pvalue"] = np.nan
                row[f"{method}_se"] = np.nan
        nw = group[group["method"].eq("newey_west_hac_lag_2")]
        pw = group[group["method"].eq("prais_winsten_ar1")]
        if len(nw) and len(pw):
            nw_sig = nw.iloc[0]["pvalue"] < 0.1
            pw_sig = pw.iloc[0]["pvalue"] < 0.1
            row["nw_pw_direction_consistent"] = int(np.sign(nw.iloc[0]["coef"]) == np.sign(pw.iloc[0]["coef"]))
            row["nw_pw_sig10_consistent"] = int(nw_sig == pw_sig)
        else:
            row["nw_pw_direction_consistent"] = np.nan
            row["nw_pw_sig10_consistent"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def narrative_for_outcome(results: pd.DataFrame, outcome: str) -> str:
    subset = results[(results["outcome"].eq(outcome)) & (results["method"].eq(f"newey_west_hac_lag_{HAC_LAG_QUARTERLY}"))]
    if subset.empty:
        return "无法估计。"
    level = subset[subset["term"].eq("high_x_post")].iloc[0]
    slope = subset[subset["term"].eq("high_x_time_after")].iloc[0]
    level_text = f"即时水平变化 {fmt(level['coef'])}{star(level['pvalue'])}, p={fmt(level['pvalue'])}"
    slope_text = f"后续趋势变化 {fmt(slope['coef'])}{star(slope['pvalue'])}, p={fmt(slope['pvalue'])}"
    if outcome == "p01_request_rate":
        meaning = "用于判断请求端是否在修法后扩张。"
    elif outcome in {"p02_support_rate", "p02_conditional_support_rate"}:
        meaning = "用于判断法院支持端是否同步释放。"
    elif outcome == "p03_damage_intensity":
        meaning = "用于判断赔偿强度是否体现修法目的。"
    else:
        meaning = "用于判断未支持案件中的证明和计算门槛是否仍然存在。"
    return f"{level_text}；{slope_text}。{meaning}"


def write_audit(
    case_data: pd.DataFrame,
    series: pd.DataFrame,
    results: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    commit = git_commit()
    main_rows = results[results["method"].eq(f"newey_west_hac_lag_{HAC_LAG_QUARTERLY}")].copy()
    lines = [
        "# Stage 4 Phase 8：CITS 补充性时间序列验证审计",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase8_cits_validation.py`",
        f"- 输入数据：`output/tables/analysis_dataset_clean.csv` 与 `output/tables/table5c_amount_cleaned.csv`",
        f"- 当前 git commit：`{commit}`",
        f"- 样本窗口：{MAIN_WINDOW[0]}-{MAIN_WINDOW[1]}，按裁判日期季度聚合",
        "- 政策节点：2019Q4，即 2019-11-01 修正《商标法》施行所在季度",
        "- 方法定位：CITS 是主 DID 之外的补充性验证，不替代主识别策略",
        "- 控制序列：高暴露组 vs 低暴露组",
        f"- 主标准误：Newey-West HAC，季度 lag={HAC_LAG_QUARTERLY}；并报告普通 OLS 与 Prais-Winsten AR(1) 对照",
        "",
        "## 数据完整性",
        "",
        f"- 进入 {MAIN_WINDOW[0]}-{MAIN_WINDOW[1]} 且有有效月份与暴露组的案件数：{len(case_data)}",
        f"- 季度聚合 `case_n` 加总：{int(series['case_n'].sum())}",
        f"- 聚合一致性：{'通过' if int(series['case_n'].sum()) == len(case_data) else '未通过'}",
        f"- 季度序列行数：{len(series)}，应为 {MAIN_WINDOW[0]}-{MAIN_WINDOW[1]} 的 32 个季度 × 2 个暴露组 = 64",
        f"- 小分母单元阈值：n < {MIN_CELL_N}",
        "",
        "## 变量定义",
        "",
        "- p01_request_rate：惩罚性赔偿请求率，分母为该季度该暴露组中 p01 非缺失案件。",
        "- p02_support_rate：惩罚性赔偿支持率，分母为该季度该暴露组中 p02 非缺失案件。",
        "- p02_conditional_support_rate：已请求案件中的支持率，分母为 p01=1 且 p02 非缺失案件。",
        "- p03_damage_intensity：平均 `log(1 + awarded_total_amount_num)`，作为赔偿强度指标。",
        "- p04_gatekeeping_rate：已请求但未支持案件中，存在证明困难、计算基数未成立或转向法定赔偿的比例。",
        "",
        "## Newey-West 主结果",
        "",
        "| outcome | term | coef | SE | p-value | n | 判断 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for _, row in main_rows.iterrows():
        judgement = "方向为正" if row["coef"] > 0 else "方向为负"
        if row["pvalue"] < 0.1:
            judgement += "，达到 10% 显著性"
        else:
            judgement += "，未达 10% 显著性"
        lines.append(
            "| {outcome} | {term} | {coef}{stars} | {se} | {pvalue} | {nobs} | {judgement} |".format(
                outcome=row["outcome"],
                term=row["term"],
                coef=fmt(row["coef"]),
                stars=star(row["pvalue"]),
                se=fmt(row["se"]),
                pvalue=fmt(row["pvalue"]),
                nobs=int(row["nobs"]),
                judgement=judgement,
            )
        )

    lines.extend(
        [
            "",
            "## 分变量解释",
            "",
        ]
    )
    for outcome in [spec.outcome for spec in OUTCOMES]:
        lines.append(f"- {outcome}：{narrative_for_outcome(results, outcome)}")

    consistency_rate = comparison["nw_pw_direction_consistent"].dropna().mean()
    sig_consistency_rate = comparison["nw_pw_sig10_consistent"].dropna().mean()
    lines.extend(
        [
            "",
            "## 方法对照",
            "",
            f"- Newey-West 与 Prais-Winsten 方向一致比例：{fmt(consistency_rate)}",
            f"- Newey-West 与 Prais-Winsten 10% 显著性判断一致比例：{fmt(sig_consistency_rate)}",
            "- 若普通 OLS 与自相关修正结果不同，正文解释以 Newey-West 为准，并在附表保留方法差异。",
            "",
            "## 报告使用建议",
            "",
            "- 本阶段结果应写入最终报告的“补充性验证：控制中断时间序列”部分。",
            "- 表述重点不是重新替代 DID，而是说明同一叙事在季度时间序列上是否得到支持。",
            "- p01 用于观察请求端扩张，p02 用于观察支持端是否同步扩张，p03 用于观察赔偿强度，p04 用于观察司法门槛机制。",
            "",
            "## 方法依据",
            "",
            "- Lopez Bernal, Cummins and Gasparrini 关于 ITS 分段回归教程强调，应预先设定影响模型，并区分政策后的水平变化与斜率变化。",
            "- controlled ITS 文献强调，引入控制序列可以缓解同期事件对单序列 ITS 的混淆。",
            "- Wagner, Soumerai, Zhang and Ross-Degnan 的 segmented regression 文献是 ITS 估计水平变化与趋势变化的经典依据。",
            "- Turner 等关于 ITS 方法比较的研究提示，自相关处理会影响标准误和显著性，因此本阶段同时保留 Newey-West 与 Prais-Winsten 对照。",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_reinforcement_design(sample: pd.DataFrame, policy_index: int) -> pd.DataFrame:
    high = sample["high_exposure"].astype(float)
    time = sample["time_index"].astype(float)
    post = (sample["time_index"] >= policy_index).astype(float)
    after = np.maximum(0, sample["time_index"] - policy_index + 1).astype(float)
    return pd.DataFrame(
        {
            "const": 1.0,
            "time_index": time,
            "post": post,
            "time_after": after,
            "high": high,
            "high_x_time": high * time,
            "high_x_post": high * post,
            "high_x_time_after": high * after,
        },
        index=sample.index,
    )


def fit_reinforcement_one(series: pd.DataFrame, outcome: str, outcome_label: str, spec: dict[str, object]) -> list[dict[str, object]]:
    sample = series[series[outcome].notna()].copy()
    excluded = spec["excluded_quarters"]
    if excluded:
        sample = sample[~sample["quarter_id"].isin(excluded)].copy()
    sample = sample.sort_values(["high_exposure", "time_index"]).reset_index(drop=True)
    if sample["high_exposure"].nunique() < 2:
        return []
    y = sample[outcome].astype(float)
    x = build_reinforcement_design(sample, int(spec["policy_index"])).astype(float)
    methods = [
        ("ordinary_ols", "OLS", sm.OLS(y, x).fit(), np.nan),
        (
            f"newey_west_hac_lag_{HAC_LAG_QUARTERLY}",
            "Newey-West HAC",
            sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAG_QUARTERLY}),
            np.nan,
        ),
    ]
    pw_fit, rho = prais_winsten_fit(y, x)
    methods.append(("prais_winsten_ar1", "Prais-Winsten AR(1)", pw_fit, rho))
    rows = []
    for method, method_label, fit, rho_value in methods:
        conf = fit.conf_int()
        for term, term_label in [
            ("high_x_post", "extra level change after 2021 reinforcement node"),
            ("high_x_time_after", "extra slope change after 2021 reinforcement node"),
        ]:
            rows.append(
                {
                    "node_spec": spec["node_spec"],
                    "policy_label": spec["policy_label"],
                    "interpretation": spec["interpretation"],
                    "outcome": outcome,
                    "outcome_label": outcome_label,
                    "method": method,
                    "method_label": method_label,
                    "term": term,
                    "term_label": term_label,
                    "coef": float(fit.params.get(term, np.nan)),
                    "se": float(fit.bse.get(term, np.nan)),
                    "pvalue": float(fit.pvalues.get(term, np.nan)),
                    "ci_low": float(conf.loc[term, 0]) if term in conf.index else np.nan,
                    "ci_high": float(conf.loc[term, 1]) if term in conf.index else np.nan,
                    "nobs": int(fit.nobs),
                    "r2": float(getattr(fit, "rsquared", np.nan)),
                    "rho_ar1": rho_value,
                }
            )
    return rows


def write_reinforcement_audit(results: pd.DataFrame) -> None:
    main = results[results["method"].eq(f"newey_west_hac_lag_{HAC_LAG_QUARTERLY}")].copy()
    lines = [
        "# Stage 4 Phase 8: 2021 reinforcement CITS check",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase8_cits_validation.py --node 2021`",
        f"- 输出表：`output/tables/stage4_phase8_cits_2021_reinforcement_check.csv`",
        f"- 当前 git commit：`{git_commit()}`",
        "",
        "## Newey-West 结果",
        "",
        "| node | outcome | term | coef | p-value |",
        "|---|---|---|---:|---:|",
    ]
    for _, row in main.iterrows():
        lines.append(
            f"| {row['node_spec']} | {row['outcome']} | {row['term']} | {fmt(row['coef'])}{star(row['pvalue'])} | {fmt(row['pvalue'])} |"
        )
    REINFORCEMENT_AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_main_2019_node() -> None:
    SERIES_OUT.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)

    case_data = prepare_case_level(load_base_data())
    series = aggregate_quarterly(case_data)
    all_rows = []
    for spec in OUTCOMES:
        all_rows.extend(fit_outcome(series, spec))
        if spec.outcome in FIGURES:
            plot_outcome(series, spec, FIGURES[spec.outcome])

    results = pd.DataFrame(all_rows)
    comparison = method_comparison(results)

    series.to_csv(SERIES_OUT, index=False, encoding="utf-8-sig")
    results.to_csv(RESULTS_OUT, index=False, encoding="utf-8-sig")
    comparison.to_csv(METHOD_OUT, index=False, encoding="utf-8-sig")
    write_audit(case_data, series, results, comparison)

    print(f"case_rows={len(case_data)}")
    print(f"quarterly_rows={len(series)}")
    print(f"result_rows={len(results)}")
    print(f"outputs={SERIES_OUT}; {RESULTS_OUT}; {METHOD_OUT}; {AUDIT_MD}")


def run_2021_reinforcement_node() -> None:
    if SERIES_OUT.exists():
        series = pd.read_csv(SERIES_OUT, encoding="utf-8-sig")
    else:
        case_data = prepare_case_level(load_base_data())
        series = aggregate_quarterly(case_data)
        series.to_csv(SERIES_OUT, index=False, encoding="utf-8-sig")
    rows = []
    outcome_pairs = [(spec.outcome, spec.label) for spec in OUTCOMES]
    for spec in REINFORCEMENT_SPECS:
        for outcome, label in outcome_pairs:
            rows.extend(fit_reinforcement_one(series, outcome, label, spec))
    results = pd.DataFrame(rows)
    REINFORCEMENT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REINFORCEMENT_AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(REINFORCEMENT_OUT, index=False, encoding="utf-8-sig")
    write_reinforcement_audit(results)
    print(f"result_rows={len(results)}")
    print(f"outputs={REINFORCEMENT_OUT}; {REINFORCEMENT_AUDIT_MD}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage4 phase 8 CITS validation. Use one public entrypoint for the 2019 main node and the 2021 reinforcement node.")
    parser.add_argument("--node", choices=["2019", "2021"], help="Run only one node.")
    parser.add_argument("--all-nodes", action="store_true", help="Run both the 2019 main CITS and the 2021 reinforcement check.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.all_nodes:
        run_main_2019_node()
        run_2021_reinforcement_node()
        return
    if args.node == "2021":
        run_2021_reinforcement_node()
        return
    run_main_2019_node()


if __name__ == "__main__":
    main()
