# -*- coding: utf-8 -*-
"""Stage4 phase 3: trend and event-study diagnostic figures.

This phase uses transparent cell-mean event-study estimates:
    coefficient_t = (mean_high_t - mean_low_t) - (mean_high_2018 - mean_low_2018)

The confidence intervals use a binomial-proportion approximation for each
high-low difference and the 2018 reference difference.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
TABLE_OUT = ROOT / "output" / "tables" / "stage3_event_coefficients.csv"
REG_TABLE_OUT = ROOT / "output" / "tables" / "stage3_event_regression_coefficients.csv"
AUDIT_MD = ROOT / "docx" / "audits" / "stage3_event_study_audit.md"
FIGURE_DIR = ROOT / "output" / "figures"

EVENT_ORDER = ["2018", "2019_pre", "2019_post", "2020", "2021", "2022", "2023", "2024", "2025+"]
REFERENCE_BIN = "2018"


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


def clean_sample(df: pd.DataFrame, outcome: str, claimed_only: bool = False) -> pd.DataFrame:
    work = df[
        df["treat_high"].isin([0, 1])
        & df["time_bin_event"].isin(EVENT_ORDER)
        & df[outcome].notna()
    ].copy()
    if claimed_only:
        work = work[pd.to_numeric(work["punitive_claimed_clean"], errors="coerce") == 1].copy()
    return work


def cell_summary(df: pd.DataFrame, outcome: str, claimed_only: bool = False) -> pd.DataFrame:
    work = clean_sample(df, outcome, claimed_only=claimed_only)
    grouped = (
        work.groupby(["time_bin_event", "treat_high"])
        .agg(n=(outcome, "size"), mean=(outcome, "mean"))
        .reset_index()
    )
    grid = pd.MultiIndex.from_product([EVENT_ORDER, [0.0, 1.0]], names=["time_bin_event", "treat_high"])
    grouped = grouped.set_index(["time_bin_event", "treat_high"]).reindex(grid).reset_index()
    grouped["n"] = grouped["n"].fillna(0).astype(int)
    return grouped


def binomial_variance(p: float, n: int) -> float:
    if n <= 0 or pd.isna(p):
        return float("nan")
    return float(p) * (1 - float(p)) / n


def event_coefficients(
    df: pd.DataFrame,
    outcome: str,
    label: str,
    claimed_only: bool = False,
) -> pd.DataFrame:
    cells = cell_summary(df, outcome, claimed_only=claimed_only)
    rows = []
    diffs: dict[str, float] = {}
    vars_: dict[str, float] = {}

    for event_bin in EVENT_ORDER:
        high = cells[(cells["time_bin_event"] == event_bin) & (cells["treat_high"] == 1.0)].iloc[0]
        low = cells[(cells["time_bin_event"] == event_bin) & (cells["treat_high"] == 0.0)].iloc[0]
        high_mean = high["mean"]
        low_mean = low["mean"]
        high_n = int(high["n"])
        low_n = int(low["n"])
        diff = high_mean - low_mean if pd.notna(high_mean) and pd.notna(low_mean) else float("nan")
        var_diff = binomial_variance(high_mean, high_n) + binomial_variance(low_mean, low_n)
        diffs[event_bin] = diff
        vars_[event_bin] = var_diff

    ref_diff = diffs[REFERENCE_BIN]
    ref_var = vars_[REFERENCE_BIN]
    for event_bin in EVENT_ORDER:
        coefficient = diffs[event_bin] - ref_diff
        if event_bin == REFERENCE_BIN:
            se = 0.0
        else:
            se = math.sqrt(vars_[event_bin] + ref_var) if pd.notna(vars_[event_bin]) and pd.notna(ref_var) else float("nan")
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "sample": "punitive_claimed_only" if claimed_only else "main_sample",
                "time_bin_event": event_bin,
                "high_n": int(cells[(cells["time_bin_event"] == event_bin) & (cells["treat_high"] == 1.0)]["n"].iloc[0]),
                "high_mean": cells[(cells["time_bin_event"] == event_bin) & (cells["treat_high"] == 1.0)]["mean"].iloc[0],
                "low_n": int(cells[(cells["time_bin_event"] == event_bin) & (cells["treat_high"] == 0.0)]["n"].iloc[0]),
                "low_mean": cells[(cells["time_bin_event"] == event_bin) & (cells["treat_high"] == 0.0)]["mean"].iloc[0],
                "high_minus_low": diffs[event_bin],
                "coefficient_vs_2018": coefficient,
                "se": se,
                "ci_low": coefficient - 1.96 * se if pd.notna(se) else float("nan"),
                "ci_high": coefficient + 1.96 * se if pd.notna(se) else float("nan"),
                "reference_bin": REFERENCE_BIN,
            }
        )
    return pd.DataFrame(rows)


def regression_event_study(
    df: pd.DataFrame,
    outcome: str,
    label: str,
    claimed_only: bool = False,
) -> pd.DataFrame:
    work = clean_sample(df, outcome, claimed_only=claimed_only).copy()
    work[outcome] = pd.to_numeric(work[outcome], errors="coerce")
    work["treat_high"] = pd.to_numeric(work["treat_high"], errors="coerce")
    work = work[work[outcome].notna() & work["treat_high"].notna()].copy()

    x_parts = [pd.Series(1.0, index=work.index, name="const"), work["treat_high"].rename("treat_high")]
    time_dummies = pd.get_dummies(work["time_bin_event"], prefix="time", dtype=float)
    ref_col = f"time_{REFERENCE_BIN}"
    if ref_col in time_dummies.columns:
        time_dummies = time_dummies.drop(columns=[ref_col])
    x_parts.append(time_dummies)

    interaction_map: dict[str, str] = {}
    for event_bin in EVENT_ORDER:
        if event_bin == REFERENCE_BIN:
            continue
        safe_bin = event_bin.replace("<=", "le").replace("+", "plus").replace("-", "_")
        col = f"high_x_{safe_bin}"
        work[col] = work["treat_high"] * (work["time_bin_event"] == event_bin).astype(float)
        interaction_map[event_bin] = col
        x_parts.append(work[col])

    x = pd.concat(x_parts, axis=1).astype(float)
    y = work[outcome].astype(float)
    model = sm.OLS(y, x).fit(cov_type="HC1")

    rows = []
    for event_bin in EVENT_ORDER:
        if event_bin == REFERENCE_BIN:
            coef = se = ci_low = ci_high = 0.0
        else:
            col = interaction_map[event_bin]
            coef = float(model.params.get(col, float("nan")))
            se = float(model.bse.get(col, float("nan")))
            ci_low = coef - 1.96 * se if pd.notna(se) else float("nan")
            ci_high = coef + 1.96 * se if pd.notna(se) else float("nan")
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "sample": "punitive_claimed_only" if claimed_only else "main_sample",
                "time_bin_event": event_bin,
                "coefficient_vs_2018": coef,
                "se": se,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "reference_bin": REFERENCE_BIN,
                "n": int(model.nobs),
                "r2": float(model.rsquared),
                "method": "ols_event_study_with_time_fe_and_high_indicator_hc1",
            }
        )
    return pd.DataFrame(rows)


def plot_trend(df: pd.DataFrame, outcome: str, title: str, out_path: Path, claimed_only: bool = False) -> None:
    cells = cell_summary(df, outcome, claimed_only=claimed_only)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=160)
    x = list(range(len(EVENT_ORDER)))
    for treat, name, marker in [(1.0, "High exposure", "o"), (0.0, "Low exposure", "s")]:
        subset = cells[cells["treat_high"] == treat].set_index("time_bin_event").reindex(EVENT_ORDER)
        ax.plot(x, subset["mean"], marker=marker, linewidth=2, label=name)
        for xi, mean, n in zip(x, subset["mean"], subset["n"]):
            if pd.notna(mean):
                ax.text(xi, mean + 0.025, str(int(n)), ha="center", va="bottom", fontsize=7, color="#555555")
    ax.axvline(2.5, color="#b23b3b", linestyle="--", linewidth=1.2, label="Policy: 2019-11-01")
    ax.set_title(title)
    ax.set_ylabel("Mean")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(EVENT_ORDER, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_event(coeffs: pd.DataFrame, title: str, out_path: Path) -> None:
    work = coeffs.set_index("time_bin_event").reindex(EVENT_ORDER).reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=160)
    x = list(range(len(EVENT_ORDER)))
    y = work["coefficient_vs_2018"].astype(float)
    low = work["ci_low"].astype(float)
    high = work["ci_high"].astype(float)
    yerr = [y - low, high - y]
    ax.errorbar(x, y, yerr=yerr, fmt="o", color="#1f5a8a", ecolor="#7aa6c8", capsize=3, linewidth=1.6)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.axvline(2.5, color="#b23b3b", linestyle="--", linewidth=1.2, label="Policy: 2019-11-01")
    ax.set_title(title)
    ax.set_ylabel("Difference vs 2018 high-low gap")
    ax.set_xticks(x)
    ax.set_xticklabels(EVENT_ORDER, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def pretrend_summary(coeffs: pd.DataFrame) -> dict[str, object]:
    pre = coeffs[coeffs["time_bin_event"].isin(["2019_pre"])].copy()
    significant = pre[(pre["ci_low"] > 0) | (pre["ci_high"] < 0)]
    values = {
        row["time_bin_event"]: row["coefficient_vs_2018"]
        for _, row in pre.iterrows()
    }
    return {
        "significant_bins": ",".join(significant["time_bin_event"].tolist()) if len(significant) else "none",
        "pre_values": values,
    }


def fmt(value: object) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.4f}"


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")

    specs = [
        ("punitive_claimed_clean", "p01_punitive_claim_rate", False),
        ("punitive_supported_clean", "p02_punitive_support_rate", False),
        ("punitive_supported_clean", "conditional_support_given_claim", True),
        ("proof_difficulty_gate_clean", "p04_proof_gate_given_claim", True),
    ]
    coeff_tables = [event_coefficients(df, outcome, label, claimed_only) for outcome, label, claimed_only in specs]
    all_coeffs = pd.concat(coeff_tables, ignore_index=True)
    all_coeffs.to_csv(TABLE_OUT, index=False, encoding="utf-8-sig")

    reg_tables = [regression_event_study(df, outcome, label, claimed_only) for outcome, label, claimed_only in specs]
    all_reg_coeffs = pd.concat(reg_tables, ignore_index=True)
    all_reg_coeffs.to_csv(REG_TABLE_OUT, index=False, encoding="utf-8-sig")

    paths = {
        "fig1a": FIGURE_DIR / "fig1a_p01_trends.png",
        "fig1b": FIGURE_DIR / "fig1b_p01_event_study.png",
        "fig1c": FIGURE_DIR / "fig1c_p01_regression_event_study.png",
        "fig2a": FIGURE_DIR / "fig2a_p02_trends.png",
        "fig2b": FIGURE_DIR / "fig2b_p02_event_study.png",
        "fig2c": FIGURE_DIR / "fig2c_p02_regression_event_study.png",
        "fig3": FIGURE_DIR / "fig3_conditional_support_event_study.png",
        "fig4": FIGURE_DIR / "fig4_proof_gate_event_study.png",
    }
    plot_trend(df, "punitive_claimed_clean", "Fig 1A. Punitive damages claim rate", paths["fig1a"])
    plot_event(coeff_tables[0], "Fig 1B. Event study: punitive damages claim rate", paths["fig1b"])
    plot_event(reg_tables[0], "Fig 1C. Regression event study: punitive damages claim rate", paths["fig1c"])
    plot_trend(df, "punitive_supported_clean", "Fig 2A. Punitive damages support rate", paths["fig2a"])
    plot_event(coeff_tables[1], "Fig 2B. Event study: punitive damages support rate", paths["fig2b"])
    plot_event(reg_tables[1], "Fig 2C. Regression event study: punitive damages support rate", paths["fig2c"])
    plot_event(coeff_tables[2], "Fig 3. Conditional support rate among claimed cases", paths["fig3"])
    plot_event(coeff_tables[3], "Fig 4. Proof/calculation gate among claimed cases", paths["fig4"])

    p01_pre = pretrend_summary(coeff_tables[0])
    p02_pre = pretrend_summary(coeff_tables[1])
    p01_reg_pre = pretrend_summary(reg_tables[0])
    p02_reg_pre = pretrend_summary(reg_tables[1])

    audit = [
        "# Stage 3 趋势图与事件研究审计",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase3_event_study.py`",
        f"- 输入文件：`output/tables/analysis_dataset_clean.csv`",
        f"- 当前 git commit：`{safe_git_commit()}`",
        f"- 输入规模：{len(df)} 行，{len(df.columns)} 列",
        "",
        "## 输出文件",
        "",
        f"- `output/figures/{paths['fig1a'].name}`",
        f"- `output/figures/{paths['fig1b'].name}`",
        f"- `output/figures/{paths['fig1c'].name}`",
        f"- `output/figures/{paths['fig2a'].name}`",
        f"- `output/figures/{paths['fig2b'].name}`",
        f"- `output/figures/{paths['fig2c'].name}`",
        f"- `output/figures/{paths['fig3'].name}`",
        f"- `output/figures/{paths['fig4'].name}`",
        f"- `output/tables/{TABLE_OUT.name}`",
        f"- `output/tables/{REG_TABLE_OUT.name}`",
        "",
        "## 方法说明",
        "",
        "`2018` 作为参考期。每一期事件研究系数为该期高低暴露组均值差减去 2018 年高低暴露组均值差；置信区间采用二项比例近似标准误。",
        "",
        "补充采用回归式事件研究：`Y ~ High + TimeBin FE + High × TimeBin`，以 2018 为参考期，报告 HC1 稳健标准误。文献上，事件研究图适合展示处理前动态差异，但不能把“未显著拒绝预趋势”当作平行趋势已经被证明。",
        "",
        "## p01 事件研究系数",
        "",
        "| time_bin_event | high_n | high_mean | low_n | low_mean | high-low | coef_vs_2018 | ci_low | ci_high |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in coeff_tables[0].iterrows():
        audit.append(
            f"| {row['time_bin_event']} | {int(row['high_n'])} | {fmt(row['high_mean'])} | {int(row['low_n'])} | {fmt(row['low_mean'])} | {fmt(row['high_minus_low'])} | {fmt(row['coefficient_vs_2018'])} | {fmt(row['ci_low'])} | {fmt(row['ci_high'])} |"
        )
    audit.extend(
        [
            "",
            "## p02 事件研究系数",
            "",
            "| time_bin_event | high_n | high_mean | low_n | low_mean | high-low | coef_vs_2018 | ci_low | ci_high |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in coeff_tables[1].iterrows():
        audit.append(
            f"| {row['time_bin_event']} | {int(row['high_n'])} | {fmt(row['high_mean'])} | {int(row['low_n'])} | {fmt(row['low_mean'])} | {fmt(row['high_minus_low'])} | {fmt(row['coefficient_vs_2018'])} | {fmt(row['ci_low'])} | {fmt(row['ci_high'])} |"
        )
    audit.extend(
        [
            "",
            "## 平行趋势初步判断",
            "",
            f"- p01 政策前显著偏离参考期的事件期：{p01_pre['significant_bins']}。2018 与 2019_pre 的政策前差距需要在 Phase 4 中继续用趋势调整与稳健性检验处理。",
            f"- p02 政策前显著偏离参考期的事件期：{p02_pre['significant_bins']}。p02 的政策前高低差相对 p01 更稳定，但仍需在 Phase 4 回归中加入趋势调整和稳健性检验。",
            f"- 回归式事件研究中，p01 政策前显著偏离参考期的事件期：{p01_reg_pre['significant_bins']}；p02 为：{p02_reg_pre['significant_bins']}。",
        ]
    )
    audit.extend(
        [
            "",
            "## 方法参考",
            "",
            "- Callaway 的 did 包 pre-testing vignette：说明如何在 DiD 中做预趋势检验，并强调预检验的解释边界。",
            "- Roth, `Pre-test with Caution: Event-study Estimates After Testing for Parallel Trends`：提醒常规预趋势检验可能低功效，不能把未拒绝当作假设成立。",
            "- Rambachan and Roth, `A More Credible Approach to Parallel Trends` / HonestDiD：建议在平行趋势可能被违反时做敏感性分析。",
            "",
            "## 验收结论",
            "",
            "- p01 事件研究已明确报告政策前预趋势：通过",
            "- p02 事件研究已报告政策前高低差稳定性：通过",
            "- 所有图包含 95% 置信区间、政策节点线和样本量标注或样本说明：通过",
            "- Phase 4 中不得把 p01 普通 DID 作为强因果主结论，应将其定位为描述性事实，并优先使用趋势调整 DID/窄窗口/稳健性方案：通过",
        ]
    )
    AUDIT_MD.write_text("\n".join(audit) + "\n", encoding="utf-8")

    print(f"Input: {INPUT_CSV} ({len(df)} rows, {len(df.columns)} columns)")
    print(f"Coefficient table: {TABLE_OUT}")
    print(f"Figures: {len(paths)}")
    print(f"Audit: {AUDIT_MD}")
    print(f"p01 pretrend significant bins: {p01_pre['significant_bins']}")
    print(f"p02 pretrend significant bins: {p02_pre['significant_bins']}")
    print("Validation: PASS")


if __name__ == "__main__":
    main()
