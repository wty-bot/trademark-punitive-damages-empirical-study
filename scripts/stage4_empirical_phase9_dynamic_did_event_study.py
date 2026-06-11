# -*- coding: utf-8 -*-
"""Stage4 phase 9: dynamic DID event-study supplementary validation.

This phase estimates case-level event-study regressions around the 2019-11-01
Trademark Law amendment. It is a supplementary validation and does not replace
the main DID model or the CITS checks.

Inputs:
    output/tables/analysis_dataset_clean.csv
    output/tables/table5c_amount_cleaned.csv

Outputs:
    output/tables/stage4_phase9_dynamic_did_event_coefficients.csv
    output/tables/stage4_phase9_dynamic_did_pretrend_summary.csv
    output/figures/fig_stage4_phase9_dynamic_did_p01_request_rate.png
    output/figures/fig_stage4_phase9_dynamic_did_p02_support_rate.png
    output/figures/fig_stage4_phase9_dynamic_did_p03_damage_intensity.png
    output/figures/fig_stage4_phase9_dynamic_did_p04_gatekeeping_rate.png
    docx/audits/stage4_phase9_dynamic_did_event_study_audit.md
"""

from __future__ import annotations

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
COEF_OUT = ROOT / "output" / "tables" / "stage4_phase9_dynamic_did_event_coefficients.csv"
PRETREND_OUT = ROOT / "output" / "tables" / "stage4_phase9_dynamic_did_pretrend_summary.csv"
AUDIT_MD = ROOT / "docx" / "audits" / "stage4_phase9_dynamic_did_event_study_audit.md"
FIGURE_DIR = ROOT / "output" / "figures"

MAIN_WINDOW = (2018, 2025)
EVENT_ORDER = ["2018", "2019_pre", "2019_post", "2020", "2021", "2022", "2023", "2024", "2025"]
REFERENCE_PERIOD = "2019_pre"
CONTROLS = ["legal_source_defense_clean", "doc_length_log", "reasoning_length_log"]
MODEL_SPEC = "case_level_lpm_event_period_fe_court_level_fe_controls_hc1"


@dataclass(frozen=True)
class OutcomeSpec:
    outcome: str
    label: str
    value_col: str
    sample_rule: str
    y_label: str
    figure_path: Path


OUTCOMES = [
    OutcomeSpec(
        "p01_request_rate",
        "p01 request rate",
        "punitive_claimed_clean",
        "all_valid_cases",
        "Dynamic DID coefficient",
        FIGURE_DIR / "fig_stage4_phase9_dynamic_did_p01_request_rate.png",
    ),
    OutcomeSpec(
        "p02_support_rate",
        "p02 support rate",
        "punitive_supported_clean",
        "all_valid_cases",
        "Dynamic DID coefficient",
        FIGURE_DIR / "fig_stage4_phase9_dynamic_did_p02_support_rate.png",
    ),
    OutcomeSpec(
        "p03_damage_intensity",
        "p03 mean log awarded total amount",
        "log_awarded_total",
        "all_valid_cases_with_amount",
        "Dynamic DID coefficient",
        FIGURE_DIR / "fig_stage4_phase9_dynamic_did_p03_damage_intensity.png",
    ),
    OutcomeSpec(
        "p04_gatekeeping_rate",
        "p04 gatekeeping rate among requested but unsupported cases",
        "p04_gatekeeping_flag",
        "requested_but_unsupported_cases",
        "Dynamic DID coefficient",
        FIGURE_DIR / "fig_stage4_phase9_dynamic_did_p04_gatekeeping_rate.png",
    ),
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


def fmt(value: object) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.4f}"


def load_data() -> pd.DataFrame:
    base = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    if AMOUNT_CSV.exists():
        amount = pd.read_csv(
            AMOUNT_CSV,
            encoding="utf-8-sig",
            usecols=lambda col: col in {"record_key", "awarded_total_amount_num", "log_awarded_total"},
        )
        overlap = [col for col in amount.columns if col != "record_key" and col in base.columns]
        base = base.drop(columns=overlap).merge(amount, on="record_key", how="left")
    return base


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    work = df.copy()
    numeric_cols = [
        "judgment_year",
        "treat_high",
        "punitive_claimed_clean",
        "punitive_supported_clean",
        "proof_difficulty_gate_clean",
        "calculation_base_found_clean",
        "court_shifted_to_statutory_damages_clean",
        "legal_source_defense_clean",
        "doc_length_log",
        "reasoning_length_log",
        "log_awarded_total",
        "awarded_total_amount_num",
    ]
    for col in numeric_cols:
        if col not in work.columns:
            work[col] = np.nan
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if "log_awarded_total" not in work or work["log_awarded_total"].isna().all():
        work["log_awarded_total"] = np.log1p(work["awarded_total_amount_num"])

    court_col = "court_level_wk_aligned" if "court_level_wk_aligned" in work.columns else "court_level"
    work["court_level_fe"] = work[court_col].fillna("unknown").astype(str)
    work["event_period"] = work["time_bin_event"].astype(str)
    work.loc[work["judgment_year"].eq(2025), "event_period"] = "2025"

    diagnostics = {
        "input_rows": int(len(work)),
        "excluded_2019_unknown": int(work["event_period"].eq("2019_unknown").sum()),
        "excluded_2026_incomplete": int(work["judgment_year"].eq(2026).sum()),
        "excluded_outside_window": int(~work["judgment_year"].between(MAIN_WINDOW[0], MAIN_WINDOW[1]).fillna(False).sum()),
    }

    work = work[
        work["judgment_year"].between(MAIN_WINDOW[0], MAIN_WINDOW[1])
        & work["treat_high"].isin([0, 1])
        & work["event_period"].isin(EVENT_ORDER)
    ].copy()

    claimed = work["punitive_claimed_clean"].eq(1)
    supported = work["punitive_supported_clean"].eq(1)
    unsupported_claim = claimed & ~supported
    gate_flag = (
        work["proof_difficulty_gate_clean"].eq(1)
        | work["calculation_base_found_clean"].eq(0)
        | work["court_shifted_to_statutory_damages_clean"].eq(1)
    )
    work["p04_gatekeeping_flag"] = np.select(
        [unsupported_claim & gate_flag, unsupported_claim],
        [1.0, 0.0],
        default=np.nan,
    )
    diagnostics["analysis_window_rows"] = int(len(work))
    return work, diagnostics


def sample_for_outcome(df: pd.DataFrame, spec: OutcomeSpec) -> pd.DataFrame:
    sample = df.copy()
    if spec.sample_rule == "requested_but_unsupported_cases":
        sample = sample[
            sample["punitive_claimed_clean"].eq(1)
            & ~sample["punitive_supported_clean"].eq(1)
            & sample["p04_gatekeeping_flag"].notna()
        ].copy()
    sample = sample[
        sample[spec.value_col].notna()
        & sample["event_period"].isin(EVENT_ORDER)
        & sample["treat_high"].isin([0, 1])
    ].copy()
    sample = sample.dropna(subset=CONTROLS + ["court_level_fe"])
    return sample


def drop_collinear(x: pd.DataFrame, protected: set[str]) -> tuple[pd.DataFrame, list[str]]:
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


def build_design(sample: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    parts = [
        pd.Series(1.0, index=sample.index, name="const"),
        sample["treat_high"].astype(float).rename("treat_high"),
        sample[CONTROLS].astype(float),
    ]

    event_dummies = pd.get_dummies(sample["event_period"], prefix="event", dtype=float)
    ref_event = f"event_{REFERENCE_PERIOD}"
    if ref_event in event_dummies.columns:
        event_dummies = event_dummies.drop(columns=[ref_event])
    parts.append(event_dummies)

    interaction_map: dict[str, str] = {}
    for event in EVENT_ORDER:
        if event == REFERENCE_PERIOD:
            continue
        safe_event = event.replace("+", "plus").replace("-", "_")
        col = f"high_x_{safe_event}"
        sample[col] = sample["treat_high"].astype(float) * sample["event_period"].eq(event).astype(float)
        interaction_map[event] = col
        parts.append(sample[col])

    court_dummies = pd.get_dummies(sample["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float)
    parts.append(court_dummies)

    x = pd.concat(parts, axis=1).astype(float)
    protected = {"const", "treat_high", *interaction_map.values()}
    x, dropped = drop_collinear(x, protected)
    return x, interaction_map, dropped


def fit_outcome(df: pd.DataFrame, spec: OutcomeSpec) -> tuple[pd.DataFrame, dict[str, object]]:
    sample = sample_for_outcome(df, spec)
    cell_counts = (
        sample.groupby(["event_period", "treat_high"])[spec.value_col]
        .agg(n="size", mean="mean")
        .reset_index()
    )
    y = sample[spec.value_col].astype(float)
    x, interaction_map, dropped = build_design(sample)
    fit = sm.OLS(y, x).fit(cov_type="HC1")
    conf = fit.conf_int()

    rows = []
    for event in EVENT_ORDER:
        if event == REFERENCE_PERIOD:
            coef = 0.0
            se = pvalue = ci_low = ci_high = np.nan
            term = "reference_period"
        else:
            term = interaction_map[event]
            coef = float(fit.params.get(term, np.nan))
            se = float(fit.bse.get(term, np.nan))
            pvalue = float(fit.pvalues.get(term, np.nan))
            ci_low = float(conf.loc[term, 0]) if term in conf.index else np.nan
            ci_high = float(conf.loc[term, 1]) if term in conf.index else np.nan
        event_cells = cell_counts[cell_counts["event_period"].eq(event)]
        low = event_cells[event_cells["treat_high"].eq(0)]
        high = event_cells[event_cells["treat_high"].eq(1)]
        rows.append(
            {
                "outcome": spec.outcome,
                "outcome_label": spec.label,
                "event_period": event,
                "term": term,
                "coef": coef,
                "se": se,
                "pvalue": pvalue,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "nobs": int(fit.nobs),
                "r2": float(fit.rsquared),
                "reference_period": REFERENCE_PERIOD,
                "model_spec": MODEL_SPEC,
                "sample_rule": spec.sample_rule,
                "low_n": int(low["n"].iloc[0]) if len(low) else 0,
                "low_mean": float(low["mean"].iloc[0]) if len(low) else np.nan,
                "high_n": int(high["n"].iloc[0]) if len(high) else 0,
                "high_mean": float(high["mean"].iloc[0]) if len(high) else np.nan,
            }
        )

    diagnostics = {
        "outcome": spec.outcome,
        "nobs": int(fit.nobs),
        "r2": float(fit.rsquared),
        "dropped_collinear_terms": ";".join(dropped),
        "min_cell_n": int(cell_counts["n"].min()) if len(cell_counts) else 0,
    }
    return pd.DataFrame(rows), diagnostics


def plot_dynamic(coeffs: pd.DataFrame, spec: OutcomeSpec) -> None:
    work = coeffs.set_index("event_period").reindex(EVENT_ORDER).reset_index()
    x = np.arange(len(EVENT_ORDER))
    y = work["coef"].astype(float)
    low = work["ci_low"].astype(float)
    high = work["ci_high"].astype(float)
    yerr = [y - low, high - y]

    fig, ax = plt.subplots(figsize=(9.8, 5.8), dpi=160)
    ax.errorbar(x, y, yerr=yerr, fmt="o", color="#1f5a8a", ecolor="#84a9c8", capsize=3, linewidth=1.6)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.axvline(1.5, color="#b23b3b", linestyle="--", linewidth=1.2, label="2019 Trademark Law")
    ax.axvline(4.0, color="#5f6f52", linestyle=":", linewidth=1.3, label="2021 judicial interpretation")
    ax.set_title(f"Stage4 Phase9 Dynamic DID: {spec.label}")
    ax.set_ylabel(spec.y_label)
    ax.set_xlabel(f"Event period, reference = {REFERENCE_PERIOD}")
    ax.set_xticks(x)
    ax.set_xticklabels(EVENT_ORDER, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(spec.figure_path)
    plt.close(fig)


def build_pretrend_summary(coefficients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, group in coefficients.groupby("outcome"):
        lead = group[group["event_period"].eq("2018")]
        post = group[group["event_period"].isin(["2019_post", "2020", "2021", "2022", "2023", "2024"])]
        post_positive = int((post["coef"] > 0).sum())
        post_sig10 = int(((post["pvalue"] < 0.1) & (post["event_period"] != REFERENCE_PERIOD)).sum())
        if len(lead):
            row = lead.iloc[0]
            lead_coef = row["coef"]
            lead_pvalue = row["pvalue"]
            lead_flag = bool(pd.notna(lead_pvalue) and lead_pvalue < 0.1)
        else:
            lead_coef = lead_pvalue = np.nan
            lead_flag = False
        rows.append(
            {
                "outcome": outcome,
                "reference_period": REFERENCE_PERIOD,
                "pre_lead_period": "2018",
                "pre_lead_coef": lead_coef,
                "pre_lead_pvalue": lead_pvalue,
                "pre_lead_sig10": int(lead_flag),
                "post_periods_positive_count": post_positive,
                "post_periods_sig10_count": post_sig10,
                "interpretation_note": (
                    "single pre-policy lead only; use as auxiliary no-anticipation evidence, not a mechanical proof of parallel trends"
                ),
            }
        )
    return pd.DataFrame(rows)


def outcome_narrative(coefficients: pd.DataFrame, outcome: str) -> str:
    group = coefficients[coefficients["outcome"].eq(outcome)].copy()
    post = group[group["event_period"].isin(["2019_post", "2020", "2021", "2022", "2023", "2024", "2025"])]
    sig = post[post["pvalue"] < 0.1]
    positive_after_2021 = post[post["event_period"].isin(["2021", "2022", "2023", "2024", "2025"]) & (post["coef"] > 0)]
    early = post[post["event_period"].isin(["2019_post", "2020"])]
    early_sig = early[early["pvalue"] < 0.1]

    if outcome == "p01_request_rate":
        return (
            f"2019_post/2020 显著期数 {len(early_sig)}，2021-2025 正向期数 {len(positive_after_2021)}。"
            "若后期转正或显著，应解释为请求端扩张具有延迟释放或司法解释后扩散特征。"
        )
    if outcome == "p02_support_rate":
        return (
            f"政策后达到 10% 显著性期数 {len(sig)}。"
            "若弱于 p01，说明法院支持端没有与请求端同步扩张。"
        )
    if outcome == "p03_damage_intensity":
        return (
            f"2021-2025 正向期数 {len(positive_after_2021)}。"
            "若赔偿强度后期转正，可解释为修法目的更多体现在少数案件的赔偿强度释放。"
        )
    return (
        f"政策后达到 10% 显著性期数 {len(sig)}。"
        "若门槛率未明显下降，说明证明和计算门槛仍构成制度落地约束。"
    )


def write_audit(
    coefficients: pd.DataFrame,
    pretrend: pd.DataFrame,
    diagnostics: dict[str, int],
    model_diagnostics: list[dict[str, object]],
) -> None:
    lines = [
        "# Stage 4 Phase 9：动态 DID 补充验证审计",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase9_dynamic_did_event_study.py`",
        f"- 输出表：`output/tables/stage4_phase9_dynamic_did_event_coefficients.csv`",
        f"- 当前 git commit：`{git_commit()}`",
        "- 方法定位：动态 DID 是主 DID 与 CITS 之外的补充验证，不替代主识别策略。",
        "- 主节点：2019-11-01 修正《商标法》施行；图中额外标记 2021 司法解释作为制度强化节点。",
        f"- 基准期：`{REFERENCE_PERIOD}`。",
        "- 主标准误：HC1。",
        "- 模型：个案层面 LPM + treat_high + event period FE + high × event interactions + court level FE + non-treatment controls。",
        "",
        "## 样本处理",
        "",
        f"- 原始输入行数：{diagnostics['input_rows']}",
        f"- {MAIN_WINDOW[0]}-{MAIN_WINDOW[1]} 且事件期有效的分析窗口行数：{diagnostics['analysis_window_rows']}",
        f"- 排除 `2019_unknown`：{diagnostics['excluded_2019_unknown']}",
        f"- 排除 2026 不完整年份：{diagnostics['excluded_2026_incomplete']}",
        "",
        "## Newey-HC1 动态系数",
        "",
        "| outcome | event_period | coef | SE | p-value | n | low_n | high_n |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in coefficients.iterrows():
        lines.append(
            f"| {row['outcome']} | {row['event_period']} | {fmt(row['coef'])}{star(row['pvalue'])} | "
            f"{fmt(row['se'])} | {fmt(row['pvalue'])} | {int(row['nobs'])} | "
            f"{int(row['low_n'])} | {int(row['high_n'])} |"
        )

    lines.extend(["", "## 平行趋势/预期效应辅助观察", "", "| outcome | 2018 lead coef | p-value | 说明 |", "|---|---:|---:|---|"])
    for _, row in pretrend.iterrows():
        lines.append(
            f"| {row['outcome']} | {fmt(row['pre_lead_coef'])}{star(row['pre_lead_pvalue'])} | "
            f"{fmt(row['pre_lead_pvalue'])} | {row['interpretation_note']} |"
        )

    lines.extend(["", "## 分变量解释", ""])
    for spec in OUTCOMES:
        lines.append(f"- {spec.outcome}：{outcome_narrative(coefficients, spec.outcome)}")

    lines.extend(["", "## 模型诊断", "", "| outcome | nobs | R2 | min cell n | dropped collinear terms |", "|---|---:|---:|---:|---|"])
    for item in model_diagnostics:
        lines.append(
            f"| {item['outcome']} | {item['nobs']} | {fmt(item['r2'])} | {item['min_cell_n']} | "
            f"{item['dropped_collinear_terms']} |"
        )

    lines.extend(
        [
            "",
            "## 报告口径",
            "",
            "- 本阶段不能机械写成“平行趋势已经证明”，因为 2018 是唯一主政策前 lead，只能作为辅助观察。",
            "- 若 p01 在 2019_post/2020 不显著而在 2021 后转正或显著，应写成“请求端扩张并非 2019 当季立即释放，而是在司法解释后逐步显现”。",
            "- 若 p02 弱于 p01，应写成“法院支持端没有与请求端同步扩张”。",
            "- 若 p03 后期转正，应写成“赔偿强度释放可能集中在少数案件”。",
            "- 若 p04 未明显下降，应写成“证明和计算门槛仍构成制度落地约束”。",
            "",
            "## 方法依据",
            "",
            "- Roth, Sant'Anna, Bilinski and Poe 的 DID 综述强调动态效应和事件研究图有助于展示政策效应随时间变化。",
            "- Callaway 的政策评估章节强调应区分平均处理效应和动态处理效应。",
            "- Roth 关于 pre-trend pretest caution 的研究提示，不能把有限 lead 的不显著机械解释为平行趋势已被证明。",
            "- 本项目为统一处理时点设计，不涉及 staggered adoption，因此采用统一事件期交互回归即可。",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    COEF_OUT.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)

    data, diagnostics = prepare_data(load_data())
    coef_tables = []
    model_diagnostics = []
    for spec in OUTCOMES:
        coeffs, diag = fit_outcome(data, spec)
        coef_tables.append(coeffs)
        model_diagnostics.append(diag)
        plot_dynamic(coeffs, spec)

    coefficients = pd.concat(coef_tables, ignore_index=True)
    pretrend = build_pretrend_summary(coefficients)
    coefficients.to_csv(COEF_OUT, index=False, encoding="utf-8-sig")
    pretrend.to_csv(PRETREND_OUT, index=False, encoding="utf-8-sig")
    write_audit(coefficients, pretrend, diagnostics, model_diagnostics)

    print(f"analysis_window_rows={diagnostics['analysis_window_rows']}")
    print(f"coefficient_rows={len(coefficients)}")
    print(f"outputs={COEF_OUT}; {PRETREND_OUT}; {AUDIT_MD}")


if __name__ == "__main__":
    main()
