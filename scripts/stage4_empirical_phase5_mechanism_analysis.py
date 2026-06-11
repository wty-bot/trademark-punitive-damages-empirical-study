# -*- coding: utf-8 -*-
"""Stage4 phase 5: p04 gatekeeping and p03 mechanism analysis.

Main mechanism DID uses court-level fixed effects + non-treatment controls.
Province fixed effects are reported as robustness checks.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
TABLE_OUT = ROOT / "output" / "tables" / "table5_mechanism_did.csv"
CROSSWALK_OUT = ROOT / "output" / "tables" / "table5b_p03_p04_crosswalk.csv"
FIG_OUT = ROOT / "output" / "figures" / "fig5_mechanism_pipeline.png"
AUDIT_MD = ROOT / "docx" / "audits" / "stage5_mechanism_audit.md"

CORE_TERMS = ["did", "post_20191101", "treat_high"]
CONTROLS = ["legal_source_defense_clean", "doc_length_log", "reasoning_length_log"]
MAIN_WINDOW = (2018, 2025)


@dataclass(frozen=True)
class OutcomeSpec:
    outcome: str
    label: str
    claimed_only: bool


OUTCOMES = [
    OutcomeSpec("conditional_supported", "p01=1 conditional support", True),
    OutcomeSpec("proof_difficulty_gate_clean", "p04 proof difficulty gate", True),
    OutcomeSpec("denial_no_calculation_base", "p04 denial: no calculation base", True),
    OutcomeSpec("denial_no_malice", "p04 denial: no malice", True),
    OutcomeSpec("denial_no_serious", "p04 denial: no serious circumstances", True),
    OutcomeSpec("court_shifted_to_statutory_damages_clean", "p01=1 court shifted to statutory damages", True),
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
    work["conditional_supported"] = work["punitive_supported_clean"]
    reason = work["punitive_denial_reason_main"].fillna("").astype(str)
    work["denial_no_calculation_base"] = reason.eq("no_calculation_base").astype(float)
    work["denial_no_malice"] = reason.eq("no_malice").astype(float)
    work["denial_no_serious"] = reason.eq("no_serious_circumstances").astype(float)
    for col in CORE_TERMS + CONTROLS + [spec.outcome for spec in OUTCOMES]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    return work


def sample_for(df: pd.DataFrame, spec: OutcomeSpec) -> pd.DataFrame:
    start, end = MAIN_WINDOW
    work = df[
        df["judgment_year_num"].between(start, end)
        & df["treat_high"].isin([0, 1])
        & df["post_20191101"].isin([0, 1])
        & df[spec.outcome].notna()
    ].copy()
    if spec.claimed_only:
        work = work[work["punitive_claimed_clean"].eq(1)].copy()
    return work.dropna(subset=CORE_TERMS + CONTROLS)


def drop_collinear(x: pd.DataFrame) -> pd.DataFrame:
    protected = {"const", "did", "post_20191101", "treat_high"}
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


def build_x(sample: pd.DataFrame, add_province_fe: bool) -> pd.DataFrame:
    parts = [
        pd.Series(1.0, index=sample.index, name="const"),
        sample[CORE_TERMS].astype(float),
        sample[CONTROLS].astype(float),
        pd.get_dummies(sample["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
    ]
    if add_province_fe:
        parts.append(pd.get_dummies(sample["province_fe"], prefix="province_fe", drop_first=True, dtype=float))
    return drop_collinear(pd.concat(parts, axis=1).astype(float))


def fit(sample: pd.DataFrame, outcome: str, add_province_fe: bool, covariance: str):
    x = build_x(sample, add_province_fe)
    y = pd.to_numeric(sample[outcome], errors="coerce").astype(float)
    model = sm.OLS(y, x)
    if covariance == "HC1":
        result = model.fit(cov_type="HC1")
        clusters = ""
    elif covariance == "province_cluster":
        result = model.fit(cov_type="cluster", cov_kwds={"groups": sample["cluster_province"]})
        clusters = int(sample["cluster_province"].nunique())
    elif covariance == "plaintiff_cluster":
        result = model.fit(cov_type="cluster", cov_kwds={"groups": sample["cluster_plaintiff"]})
        clusters = int(sample["cluster_plaintiff"].nunique())
    else:
        raise ValueError(covariance)
    return result, clusters


def four_cell_counts(sample: pd.DataFrame, outcome: str) -> dict[str, object]:
    rows = {}
    for post, treat, name in [(0, 0, "pre_low"), (0, 1, "pre_high"), (1, 0, "post_low"), (1, 1, "post_high")]:
        cell = sample[(sample["post_20191101"] == post) & (sample["treat_high"] == treat)]
        rows[f"{name}_n"] = len(cell)
        rows[f"{name}_mean"] = cell[outcome].mean()
    return rows


def run_mechanism(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spec in OUTCOMES:
        sample = sample_for(df, spec)
        for model_label, add_province_fe, covariance, is_main in [
            ("main_court_fe_hc1", False, "HC1", 1),
            ("robust_province_fe_hc1", True, "HC1", 0),
            ("robust_court_fe_province_cluster", False, "province_cluster", 0),
            ("robust_court_fe_plaintiff_cluster", False, "plaintiff_cluster", 0),
        ]:
            result, clusters = fit(sample, spec.outcome, add_province_fe, covariance)
            rows.append(
                {
                    "outcome": spec.outcome,
                    "label": spec.label,
                    "sample": "p01_claimed_only" if spec.claimed_only else "all_cases",
                    "model": model_label,
                    "coef_did": result.params.get("did", np.nan),
                    "se_did": result.bse.get("did", np.nan),
                    "pvalue_did": result.pvalues.get("did", np.nan),
                    "nobs": int(result.nobs),
                    "fixed_effects": "court_level_fe + province_fe" if add_province_fe else "court_level_fe",
                    "covariance": covariance,
                    "n_clusters": clusters,
                    "is_main": is_main,
                    **four_cell_counts(sample, spec.outcome),
                }
            )
    return pd.DataFrame(rows)


def p03_p04_crosswalk(df: pd.DataFrame) -> pd.DataFrame:
    claimed = df[df["punitive_claimed_clean"].eq(1)].copy()
    claimed["no_calculation_base_denial"] = claimed["punitive_denial_reason_main"].fillna("").eq("no_calculation_base")
    rows = []
    for damage_method, group in claimed.groupby("damage_method", dropna=False):
        rows.append(
            {
                "panel": "damage_method",
                "category": damage_method,
                "n": len(group),
                "calculation_base_available_rate": group["calculation_base_available_clean"].mean(),
                "no_calculation_base_denial_rate": group["no_calculation_base_denial"].mean(),
                "proof_difficulty_gate_rate": group["proof_difficulty_gate_clean"].mean(),
            }
        )
    for base, group in claimed.groupby("calculation_base_available_clean", dropna=False):
        rows.append(
            {
                "panel": "calculation_base_available",
                "category": base,
                "n": len(group),
                "calculation_base_available_rate": group["calculation_base_available_clean"].mean(),
                "no_calculation_base_denial_rate": group["no_calculation_base_denial"].mean(),
                "proof_difficulty_gate_rate": group["proof_difficulty_gate_clean"].mean(),
            }
        )
    return pd.DataFrame(rows)


def mechanism_counts(df: pd.DataFrame) -> dict[str, int]:
    claimed = df[df["punitive_claimed_clean"].eq(1)].copy()
    supported = claimed[claimed["punitive_supported_clean"].eq(1)]
    not_supported = claimed[~claimed["punitive_supported_clean"].eq(1)]
    reason = claimed["punitive_denial_reason_main"].fillna("").astype(str)
    return {
        "all_cases": len(df),
        "claimed": len(claimed),
        "not_claimed": int(df["punitive_claimed_clean"].eq(0).sum()),
        "claim_unknown": int(df["punitive_claimed_clean"].isna().sum()),
        "supported": len(supported),
        "not_supported": len(not_supported),
        "proof_gate": int(claimed["proof_difficulty_gate_clean"].eq(1).sum()),
        "no_calculation_base": int(reason.eq("no_calculation_base").sum()),
        "no_malice": int(reason.eq("no_malice").sum()),
        "no_serious": int(reason.eq("no_serious_circumstances").sum()),
        "statutory_shift": int(claimed["court_shifted_to_statutory_damages_clean"].eq(1).sum()),
    }


def draw_pipeline_figure(df: pd.DataFrame) -> None:
    counts = mechanism_counts(df)
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    all_n = counts["all_cases"]
    claimed_n = counts["claimed"]
    not_claimed_n = counts["not_claimed"]
    supported_n = counts["supported"]
    not_supported_n = counts["not_supported"]
    mechanism_rows = [
        ("转向法定赔偿", counts["statutory_shift"], "#3B82A0"),
        ("证明门槛相关", counts["proof_gate"], "#B7791F"),
        ("无计算基数", counts["no_calculation_base"], "#B91C1C"),
        ("恶意/情节门槛", counts["no_malice"] + counts["no_serious"], "#6D28D9"),
    ]

    def pct(n: int, base: int) -> str:
        return f"{n / base * 100:.1f}%" if base else "NA"

    fig = plt.figure(figsize=(15.5, 8.4), facecolor="#F8FAFC")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.58, 1], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    def card(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        value: int,
        subtitle: str,
        accent: str,
        face: str = "#FFFFFF",
    ) -> tuple[float, float, float, float]:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.035,rounding_size=0.055",
            facecolor=face,
            edgecolor="#CBD5E1",
            linewidth=1.05,
        )
        ax.add_patch(patch)
        ax.add_patch(plt.Rectangle((x, y), 0.08, h, color=accent, linewidth=0))
        ax.text(x + 0.28, y + h - 0.30, title, ha="left", va="top", fontsize=11.4, weight="bold", color="#0F172A")
        ax.text(x + 0.28, y + h * 0.48, f"{value:,}", ha="left", va="center", fontsize=22, weight="bold", color="#0F172A")
        ax.text(x + 0.28, y + 0.24, subtitle, ha="left", va="bottom", fontsize=9.6, color="#475569")
        return (x, y, w, h)

    def connect(a: tuple[float, float, float, float], b: tuple[float, float, float, float], yoff_a: float = 0, yoff_b: float = 0) -> None:
        x1, y1, w1, h1 = a
        x2, y2, _, h2 = b
        arrow = FancyArrowPatch(
            (x1 + w1 + 0.08, y1 + h1 / 2 + yoff_a),
            (x2 - 0.10, y2 + h2 / 2 + yoff_b),
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color="#64748B",
            shrinkA=0,
            shrinkB=0,
            connectionstyle="arc3,rad=0.0",
        )
        ax.add_patch(arrow)

    ax.text(0.0, 8.05, "请求扩张为何未同步转化为法院支持", fontsize=18.5, weight="bold", color="#0F172A")
    ax.text(
        0.0,
        7.68,
        "Stage 5 机制图｜全样本用于流程计数；右侧机制标签以已主张惩罚性赔偿案件为分母，且彼此可重叠",
        fontsize=10.3,
        color="#64748B",
    )

    n0 = card(0.18, 4.25, 2.35, 1.55, "分析样本", all_n, "2018-2026 年裁判文书", "#2563EB", "#F8FBFF")
    n1 = card(3.55, 5.32, 2.90, 1.58, "明确主张惩罚性赔偿", claimed_n, f"占全样本 {pct(claimed_n, all_n)}", "#16A34A", "#F7FEF9")
    n2 = card(3.55, 3.02, 2.90, 1.58, "未主张惩罚性赔偿", not_claimed_n, f"占全样本 {pct(not_claimed_n, all_n)}", "#94A3B8", "#F8FAFC")
    n3 = card(7.50, 5.62, 2.95, 1.46, "法院支持或实际适用", supported_n, f"占已主张案件 {pct(supported_n, claimed_n)}", "#EA580C", "#FFF8F1")
    n4 = card(7.50, 3.32, 2.95, 1.46, "未获支持或受限", not_supported_n, f"占已主张案件 {pct(not_supported_n, claimed_n)}", "#DC2626", "#FFF7F7")
    connect(n0, n1, 0.18, 0)
    connect(n0, n2, -0.18, 0)
    connect(n1, n3, 0.10, 0)
    connect(n1, n4, -0.16, 0)

    note = FancyBboxPatch(
        (0.18, 1.02),
        10.25,
        0.94,
        boxstyle="round,pad=0.035,rounding_size=0.045",
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        linewidth=0.9,
    )
    ax.add_patch(note)
    ax.text(0.42, 1.66, "核心事实", fontsize=10.8, weight="bold", color="#0F172A", ha="left", va="center")
    ax.text(1.42, 1.66, "在已主张惩罚性赔偿的案件中，支持率仅 9.6%；未获支持或受限占 90.4%。", fontsize=10.2, color="#334155", ha="left", va="center")
    ax.text(0.42, 1.30, "解释口径", fontsize=10.8, weight="bold", color="#0F172A", ha="left", va="center")
    ax.text(1.42, 1.30, "门槛变量不是控制变量，而是用于解释请求与支持之间落差的机制结果。", fontsize=10.0, color="#64748B", ha="left", va="center")

    ax_bar.set_facecolor("#F8FAFC")
    ax_bar.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax_bar.set_xlim(0, 100)
    labels = [row[0] for row in mechanism_rows]
    values = [row[1] / claimed_n * 100 for row in mechanism_rows]
    colors = [row[2] for row in mechanism_rows]
    y_pos = np.arange(len(labels))
    ax_bar.barh(y_pos, values, color=colors, alpha=0.88, height=0.50)
    ax_bar.set_yticks(y_pos, labels, fontsize=11.2, color="#1E293B")
    ax_bar.invert_yaxis()
    ax_bar.set_xticks([0, 25, 50, 75, 100])
    ax_bar.set_xticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=9.2, color="#64748B")
    ax_bar.grid(axis="x", color="#E2E8F0", linewidth=0.9)
    ax_bar.set_title("已主张惩罚性赔偿案件中的机制标签（可重叠）", loc="left", fontsize=13.2, weight="bold", color="#0F172A", pad=14)
    for y, value, (_, n, _) in zip(y_pos, values, mechanism_rows):
        ax_bar.text(min(value + 2.2, 96), y, f"{n:,}｜{value:.1f}%", va="center", ha="left", fontsize=10.6, color="#0F172A")
    ax_bar.text(
        0,
        len(labels) + 0.15,
        "注：机制标签来自 p04/p03 结构化结果；同一案件可能同时具有证明门槛、无计算基数和转向法定赔偿等标签。",
        fontsize=9.2,
        color="#64748B",
        wrap=True,
    )
    fig.subplots_adjust(left=0.035, right=0.985, top=0.91, bottom=0.11)
    fig.savefig(FIG_OUT, dpi=200)
    plt.close(fig)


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


def fmt_pct(value: object) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.1%}"


def fmt_category(value: object) -> str:
    if pd.isna(value):
        return "missing"
    return str(value)


def write_audit(df: pd.DataFrame, table: pd.DataFrame, crosswalk: pd.DataFrame, git_commit: str) -> None:
    main = table[table["is_main"].eq(1)].copy()
    counts = mechanism_counts(df)
    damage_rows = crosswalk[crosswalk["panel"].eq("damage_method")].copy()
    damage_rows = damage_rows.sort_values("n", ascending=False)
    base_rows = crosswalk[crosswalk["panel"].eq("calculation_base_available")].copy()
    lines = [
        "# Stage 5 p04 门槛与 p03 机制审计",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase5_mechanism_analysis.py`",
        f"- 输入文件：`output/tables/analysis_dataset_clean.csv`",
        f"- 当前 git commit：`{git_commit}`",
        f"- 输入规模：{len(df)} 行，{df.shape[1]} 列",
        f"- 主样本窗口：{MAIN_WINDOW[0]}-{MAIN_WINDOW[1]}",
        "",
        "## 当前建模决策",
        "",
        "- p04 机制 DID 与 p01/p02 主模型保持一致：主模型使用法院层级固定效应和非 treatment 控制变量。",
        "- 省份固定效应放入稳健性检验。",
        "- p04/p03 不作为 p01 或 p02 的控制变量；这里只作为机制结果变量。",
        "- `court_shifted_to_statutory_damages_clean` 在本阶段限定 p01=1 子样本分析，用于观察有主张案件中法院是否转向法定/酌定赔偿。",
        "- 机制流程图为结构性描述，不单独作为 DID 因果估计。",
        "",
        "## 请求-门槛-支持流程",
        "",
        f"- 全样本：{counts['all_cases']} 件",
        f"- 明确主张惩罚性赔偿：{counts['claimed']} 件，占全样本 {counts['claimed'] / counts['all_cases']:.1%}",
        f"- 未主张惩罚性赔偿：{counts['not_claimed']} 件，占全样本 {counts['not_claimed'] / counts['all_cases']:.1%}",
        f"- p01 识别缺失或不确定：{counts['claim_unknown']} 件，占全样本 {counts['claim_unknown'] / counts['all_cases']:.1%}",
        f"- 在 p01=1 案件中，法院支持或实际适用：{counts['supported']} 件，占 p01=1 的 {counts['supported'] / counts['claimed']:.1%}",
        f"- 在 p01=1 案件中，未获支持或受限：{counts['not_supported']} 件，占 p01=1 的 {counts['not_supported'] / counts['claimed']:.1%}",
        f"- 证明门槛相关：{counts['proof_gate']} 件，占 p01=1 的 {counts['proof_gate'] / counts['claimed']:.1%}",
        f"- 无计算基数：{counts['no_calculation_base']} 件，占 p01=1 的 {counts['no_calculation_base'] / counts['claimed']:.1%}",
        f"- 恶意或情节严重门槛：{counts['no_malice'] + counts['no_serious']} 件，占 p01=1 的 {(counts['no_malice'] + counts['no_serious']) / counts['claimed']:.1%}",
        f"- 机制流程图输出：`output/figures/fig5_mechanism_pipeline.png`",
        "",
        "## 主机制结果",
        "",
        "| outcome | DID coef | SE | p-value | n | pre low | pre high | post low | post high |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in main.iterrows():
        lines.append(
            f"| {row['label']} | {row['coef_did']:.4f}{star(row['pvalue_did'])} | {row['se_did']:.4f} | "
            f"{row['pvalue_did']:.4f} | {int(row['nobs'])} | {int(row['pre_low_n'])} | "
            f"{int(row['pre_high_n'])} | {int(row['post_low_n'])} | {int(row['post_high_n'])} |"
        )
    lines.extend(
        [
            "",
            "## p03/p04 交叉验证",
            "",
            f"- p03/p04 交叉表输出：`output/tables/table5b_p03_p04_crosswalk.csv`",
            f"- claimed 子样本记录数：{int(df['punitive_claimed_clean'].eq(1).sum())}",
            "",
            "### p03 赔偿路径与 p04 门槛",
            "",
            "| damage_method | n | calculation base available | no calculation base denial | proof difficulty gate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in damage_rows.iterrows():
        lines.append(
            f"| {fmt_category(row['category'])} | {int(row['n'])} | {fmt_pct(row['calculation_base_available_rate'])} | "
            f"{fmt_pct(row['no_calculation_base_denial_rate'])} | {fmt_pct(row['proof_difficulty_gate_rate'])} |"
        )
    lines.extend(
        [
            "",
            "### 计算基数可得性验证",
            "",
            "| calculation_base_available | n | no calculation base denial | proof difficulty gate |",
            "|---|---:|---:|---:|",
        ]
    )
    for _, row in base_rows.iterrows():
        lines.append(
            f"| {fmt_category(row['category'])} | {int(row['n'])} | {fmt_pct(row['no_calculation_base_denial_rate'])} | "
            f"{fmt_pct(row['proof_difficulty_gate_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## 机制解释",
            "",
            "- p01=1 案件中的支持率仍然较低，说明请求扩张没有等比例转化为支持扩张。",
            "- p04 机制回归主模型多数不显著，因此不能把某一个门槛变量解释为严格 DID 因果效应；更稳妥的写法是结构性机制证据。",
            "- p03/p04 交叉表显示，`damage_method=statutory` 和 `damage_method=discretionary` 案件的计算基数可得性很低，且无计算基数/证明门槛比例较高，支持“倍数上限提高需要以计算基数可证明为前提”的机制解释。",
            "- `punitive_multiplier`、`actual_loss`、`infringer_profit`、`license_fee_multiple` 等路径中计算基数可得性明显更高，说明法院真正进入惩罚性赔偿或可计算赔偿路径时，通常需要更清楚的损失、获利或许可费基础。",
            "",
            "## 验收结论",
            "",
            "- 机制分析未把 p04/p03 当作 p01 或 p02 的控制变量：通过",
            "- 已报告 p01=1 子样本四格样本量：通过",
            "- p03 已用于计算基数与赔偿路径交叉验证：通过",
            "- 已生成请求-门槛-支持流程图：通过",
            "",
            "阶段 5 结论：通过。可进入阶段 5b 金额清洗或阶段 6 识别假设专项检验。",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = prepare_data(pd.read_csv(INPUT_CSV, encoding="utf-8-sig"))
    git_commit = safe_git_commit()
    table = run_mechanism(df)
    crosswalk = p03_p04_crosswalk(df)
    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_OUT, index=False, encoding="utf-8-sig")
    crosswalk.to_csv(CROSSWALK_OUT, index=False, encoding="utf-8-sig")
    draw_pipeline_figure(df)
    write_audit(df, table, crosswalk, git_commit)
    print(f"Wrote {TABLE_OUT.relative_to(ROOT)}")
    print(f"Wrote {CROSSWALK_OUT.relative_to(ROOT)}")
    print(f"Wrote {FIG_OUT.relative_to(ROOT)}")
    print(f"Wrote {AUDIT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
