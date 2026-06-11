# -*- coding: utf-8 -*-
"""Stage4 phase 5b: clean p03 amount fields and run amount extensions."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
OUT_CLEAN = ROOT / "output" / "tables" / "table5c_amount_cleaned.csv"
OUT_DESC = ROOT / "output" / "tables" / "table5d_amount_descriptives.csv"
OUT_DID = ROOT / "output" / "tables" / "table5e_amount_did_extension.csv"
OUT_INTENSITY = ROOT / "output" / "tables" / "table5f_punitive_intensity_summary.csv"
OUT_SAMPLE = ROOT / "output" / "tables" / "table5g_amount_validation_sample.csv"
FIG_OUT = ROOT / "output" / "figures" / "fig5b_amount_distribution.png"
AUDIT_MD = ROOT / "docx" / "audits" / "stage5b_amount_cleaning_audit.md"

MAIN_WINDOW = (2018, 2025)
CORE_TERMS = ["did", "post_20191101", "treat_high"]
CONTROLS = ["legal_source_defense_clean", "doc_length_log", "reasoning_length_log"]

AMOUNT_TARGETS = {
    "claimed_total_amount_num": ["claimed_total_raw", "claimed_total_compensation_raw"],
    "claimed_punitive_amount_num": ["claimed_punitive_amount_raw"],
    "awarded_total_amount_num": ["awarded_total_raw", "total_awarded_amount_raw"],
    "awarded_economic_loss_num": ["awarded_economic_loss_raw"],
    "awarded_reasonable_expenses_num": ["awarded_reasonable_expenses_raw", "reasonable_expenses_awarded_raw"],
    "supported_punitive_amount_num": ["supported_punitive_amount_raw"],
}

MULTIPLIER_TARGETS = {
    "claimed_punitive_multiplier_num": ["claimed_punitive_multiplier_raw"],
    "supported_punitive_multiplier_num": ["supported_punitive_multiplier_raw"],
}

CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "壹": 1,
    "二": 2,
    "贰": 2,
    "两": 2,
    "三": 3,
    "叁": 3,
    "四": 4,
    "肆": 4,
    "五": 5,
    "伍": 5,
    "六": 6,
    "陆": 6,
    "七": 7,
    "柒": 7,
    "八": 8,
    "捌": 8,
    "九": 9,
    "玖": 9,
}
CN_UNITS = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}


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


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return (
        text.replace("，", ",")
        .replace("．", ".")
        .replace("人民币", "")
        .replace("RMB", "")
        .replace("rmb", "")
        .replace("￥", "")
        .replace(" ", "")
    )


def chinese_number_to_float(text: str) -> float | None:
    text = text.strip().replace("整", "")
    if not text:
        return None
    if text in CN_DIGITS:
        return float(CN_DIGITS[text])
    total = 0
    current = 0
    seen = False
    for char in text:
        if char in CN_DIGITS:
            current = CN_DIGITS[char]
            seen = True
        elif char in CN_UNITS:
            unit = CN_UNITS[char]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
            seen = True
        else:
            return None
    if seen:
        return float(total + current)
    return None


def has_masked_amount(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in ["****", "＊＊", "xx", "××", "--", "无法", "不详"])


def parse_amount_one(value: object) -> tuple[float | None, str]:
    text = normalize_text(value)
    if not text or has_masked_amount(text):
        return None, "missing_or_masked"

    def extract_amounts(segment: str) -> list[float]:
        found: list[float] = []
        # Arabic amounts: 12,345.67万元 / 12万元 / 123元
        for match in re.finditer(r"(?<![0-9])([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)(万余元|万元|万|元)", segment):
            raw_num, unit = match.groups()
            number = float(raw_num.replace(",", ""))
            if unit in {"万余元", "万元", "万"}:
                number *= 10000
            found.append(number)

        # Chinese numeral amounts: 贰拾万元 / 三千元
        cn_pattern = r"([零〇一壹二贰两三叁四肆五伍六陆七柒八捌九玖十拾百佰千仟]+)(万余元|万元|万|元)"
        for match in re.finditer(cn_pattern, segment):
            number = chinese_number_to_float(match.group(1))
            if number is None:
                continue
            if match.group(2) in {"万余元", "万元", "万"}:
                number *= 10000
            found.append(number)
        return found

    # If an explicit total marker exists, prefer the amount after the last marker.
    # This avoids double counting texts like "10万元、5000元，合计108361.60元".
    total_markers = ["合计", "共计", "总计", "总额", "共人民币", "共"]
    marker_positions = [(text.rfind(marker), marker) for marker in total_markers if text.rfind(marker) >= 0]
    if marker_positions:
        pos, marker = max(marker_positions, key=lambda item: item[0])
        tail = text[pos + len(marker) :]
        tail_amounts = extract_amounts(tail)
        if tail_amounts:
            note = f"explicit_total_after_{marker}"
            if "含合理" in text or "包括合理" in text or "合理费用" in text or "合理开支" in text:
                note += "_includes_expenses"
            return float(tail_amounts[0]), note

    amounts = extract_amounts(text)
    if not amounts:
        return None, "no_amount_found"
    total = float(sum(amounts))
    note = "single_amount" if len(amounts) == 1 else f"sum_{len(amounts)}_amounts"
    if "含合理" in text or "包括合理" in text or "合理费用" in text or "合理开支" in text:
        note += "_includes_expenses"
    return total, note


def parse_amount_from_sources(row: pd.Series, source_cols: list[str]) -> tuple[float | None, str, str]:
    for col in source_cols:
        value, note = parse_amount_one(row.get(col))
        if value is not None:
            return value, col, note
    notes = []
    for col in source_cols:
        raw = row.get(col)
        if pd.notna(raw) and str(raw).strip():
            notes.append(f"{col}:{parse_amount_one(raw)[1]}")
    return None, "", ";".join(notes) if notes else "all_missing"


def parse_multiplier_one(value: object) -> tuple[float | None, str]:
    text = normalize_text(value)
    if not text or has_masked_amount(text):
        return None, "missing_or_masked"
    nums: list[float] = []
    nums.extend(float(x) for x in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:倍|的倍数)", text))
    for cn in re.findall(r"([一二两三四五六七八九十壹贰叁肆伍陆柒捌玖拾]+)\s*倍", text):
        parsed = chinese_number_to_float(cn)
        if parsed is not None:
            nums.append(parsed)
    if not nums:
        return None, "no_multiplier_found"
    return max(nums), "range_or_phrase_max" if len(nums) > 1 or any(x in text for x in ["以上", "以下", "-", "至", "到"]) else "single_multiplier"


def parse_multiplier_from_sources(row: pd.Series, source_cols: list[str]) -> tuple[float | None, str, str]:
    for col in source_cols:
        value, note = parse_multiplier_one(row.get(col))
        if value is not None:
            return value, col, note
    return None, "", "all_missing_or_unparsed"


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for target, sources in AMOUNT_TARGETS.items():
        parsed = work.apply(lambda row: parse_amount_from_sources(row, sources), axis=1)
        work[target] = [item[0] for item in parsed]
        work[f"{target}_source"] = [item[1] for item in parsed]
        work[f"{target}_parse_note"] = [item[2] for item in parsed]
    for target, sources in MULTIPLIER_TARGETS.items():
        parsed = work.apply(lambda row: parse_multiplier_from_sources(row, sources), axis=1)
        work[target] = [item[0] for item in parsed]
        work[f"{target}_source"] = [item[1] for item in parsed]
        work[f"{target}_parse_note"] = [item[2] for item in parsed]

    work["amount_includes_expenses"] = (
        work[[f"{col}_parse_note" for col in AMOUNT_TARGETS]]
        .fillna("")
        .agg(" ".join, axis=1)
        .str.contains("includes_expenses", regex=False)
        .astype(int)
    )
    work["award_to_claim_ratio"] = work["awarded_total_amount_num"] / work["claimed_total_amount_num"]
    work.loc[~np.isfinite(work["award_to_claim_ratio"]) | (work["award_to_claim_ratio"] < 0), "award_to_claim_ratio"] = np.nan
    work.loc[work["award_to_claim_ratio"] > 5, "award_to_claim_ratio"] = np.nan
    work["punitive_award_to_claim_ratio"] = work["supported_punitive_amount_num"] / work["claimed_punitive_amount_num"]
    work.loc[~np.isfinite(work["punitive_award_to_claim_ratio"]) | (work["punitive_award_to_claim_ratio"] < 0), "punitive_award_to_claim_ratio"] = np.nan
    work.loc[work["punitive_award_to_claim_ratio"] > 5, "punitive_award_to_claim_ratio"] = np.nan
    work["log_claimed_total"] = np.log1p(work["claimed_total_amount_num"])
    work["log_awarded_total"] = np.log1p(work["awarded_total_amount_num"])
    work["log_claimed_punitive_amount"] = np.log1p(work["claimed_punitive_amount_num"])
    work["log_supported_punitive_amount"] = np.log1p(work["supported_punitive_amount_num"])
    work["claimed_multiplier_ge_3"] = (work["claimed_punitive_multiplier_num"] >= 3).astype(float)
    work.loc[work["claimed_punitive_multiplier_num"].isna(), "claimed_multiplier_ge_3"] = np.nan
    work["claimed_multiplier_ge_5"] = (work["claimed_punitive_multiplier_num"] >= 5).astype(float)
    work.loc[work["claimed_punitive_multiplier_num"].isna(), "claimed_multiplier_ge_5"] = np.nan
    work["supported_multiplier_ge_3"] = (work["supported_punitive_multiplier_num"] >= 3).astype(float)
    work.loc[work["supported_punitive_multiplier_num"].isna(), "supported_multiplier_ge_3"] = np.nan
    work["supported_multiplier_ge_5"] = (work["supported_punitive_multiplier_num"] >= 5).astype(float)
    work.loc[work["supported_punitive_multiplier_num"].isna(), "supported_multiplier_ge_5"] = np.nan
    work["above_300w_award"] = (work["awarded_total_amount_num"] > 3_000_000).astype(float)
    work.loc[work["awarded_total_amount_num"].isna(), "above_300w_award"] = np.nan
    work["above_500w_award"] = (work["awarded_total_amount_num"] > 5_000_000).astype(float)
    work.loc[work["awarded_total_amount_num"].isna(), "above_500w_award"] = np.nan
    work["near_300w_award"] = work["awarded_total_amount_num"].between(2_800_000, 3_200_000).astype(float)
    work.loc[work["awarded_total_amount_num"].isna(), "near_300w_award"] = np.nan
    work["near_500w_award"] = work["awarded_total_amount_num"].between(4_800_000, 5_200_000).astype(float)
    work.loc[work["awarded_total_amount_num"].isna(), "near_500w_award"] = np.nan

    work["judgment_year_num"] = pd.to_numeric(work["judgment_year"], errors="coerce")
    court_col = "court_level_wk_aligned" if "court_level_wk_aligned" in work.columns else "court_level"
    work["court_level_fe"] = work[court_col].fillna("unknown").astype(str)
    for col in CORE_TERMS + CONTROLS:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    return work


def four_cell_summary(df: pd.DataFrame, variable: str) -> list[dict[str, object]]:
    rows = []
    for post, treat, label in [(0, 0, "pre_low"), (0, 1, "pre_high"), (1, 0, "post_low"), (1, 1, "post_high")]:
        cell = df[(df["post_20191101"] == post) & (df["treat_high"] == treat)]
        s = pd.to_numeric(cell[variable], errors="coerce").dropna()
        rows.append(
            {
                "section": "four_cell",
                "variable": variable,
                "cell": label,
                "n": len(s),
                "mean": s.mean() if len(s) else np.nan,
                "median": s.median() if len(s) else np.nan,
                "p25": s.quantile(0.25) if len(s) else np.nan,
                "p75": s.quantile(0.75) if len(s) else np.nan,
                "p90": s.quantile(0.90) if len(s) else np.nan,
                "coverage": len(s) / len(cell) if len(cell) else np.nan,
            }
        )
    return rows


def descriptive_tables(df: pd.DataFrame) -> pd.DataFrame:
    variables = [
        "claimed_total_amount_num",
        "claimed_punitive_amount_num",
        "claimed_punitive_multiplier_num",
        "awarded_total_amount_num",
        "supported_punitive_amount_num",
        "supported_punitive_multiplier_num",
        "award_to_claim_ratio",
        "punitive_award_to_claim_ratio",
        "claimed_multiplier_ge_3",
        "claimed_multiplier_ge_5",
        "supported_multiplier_ge_3",
        "supported_multiplier_ge_5",
        "above_300w_award",
        "above_500w_award",
        "near_300w_award",
        "near_500w_award",
    ]
    rows = []
    for variable in variables:
        s = pd.to_numeric(df[variable], errors="coerce").dropna()
        rows.append(
            {
                "section": "overall",
                "variable": variable,
                "cell": "all",
                "n": len(s),
                "mean": s.mean() if len(s) else np.nan,
                "median": s.median() if len(s) else np.nan,
                "p25": s.quantile(0.25) if len(s) else np.nan,
                "p75": s.quantile(0.75) if len(s) else np.nan,
                "p90": s.quantile(0.90) if len(s) else np.nan,
                "coverage": len(s) / len(df),
            }
        )
        rows.extend(four_cell_summary(df, variable))
    return pd.DataFrame(rows)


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


def fit_amount_did(df: pd.DataFrame) -> pd.DataFrame:
    outcomes = [
        ("log_claimed_punitive_amount", "请求惩罚性赔偿金额（log）", "请求端"),
        ("claimed_punitive_multiplier_num", "请求惩罚性赔偿倍数", "请求端"),
        ("claimed_multiplier_ge_5", "请求达到5倍", "请求端"),
        ("log_supported_punitive_amount", "支持惩罚性赔偿金额（log）", "法院端"),
        ("supported_punitive_multiplier_num", "支持惩罚性赔偿倍数", "法院端"),
        ("supported_multiplier_ge_5", "支持达到5倍", "法院端"),
        ("log_awarded_total", "判赔总额（log）", "吸收路径"),
        ("award_to_claim_ratio", "判赔/请求比例", "吸收路径"),
        ("above_300w_award", "判赔超过300万", "法定上限"),
        ("above_500w_award", "判赔超过500万", "法定上限"),
    ]
    rows = []
    start, end = MAIN_WINDOW
    for outcome, label, group in outcomes:
        sample = df[
            df["judgment_year_num"].between(start, end)
            & df["treat_high"].isin([0, 1])
            & df["post_20191101"].isin([0, 1])
            & df[outcome].notna()
        ].dropna(subset=CORE_TERMS + CONTROLS)
        if len(sample) < 30:
            continue
        parts = [
            pd.Series(1.0, index=sample.index, name="const"),
            sample[CORE_TERMS + CONTROLS].astype(float),
            pd.get_dummies(sample["court_level_fe"], prefix="court_level_fe", drop_first=True, dtype=float),
        ]
        x = drop_collinear(pd.concat(parts, axis=1).astype(float))
        y = pd.to_numeric(sample[outcome], errors="coerce").astype(float)
        result = sm.OLS(y, x).fit(cov_type="HC1")
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "outcome_group": group,
                "coef_did": result.params.get("did", np.nan),
                "se_did": result.bse.get("did", np.nan),
                "pvalue_did": result.pvalues.get("did", np.nan),
                "ci_low": result.params.get("did", np.nan) - 1.96 * result.bse.get("did", np.nan),
                "ci_high": result.params.get("did", np.nan) + 1.96 * result.bse.get("did", np.nan),
                "nobs": int(result.nobs),
                "fixed_effects": "court_level_fe",
                "covariance": "HC1",
                "window": f"{start}-{end}",
            }
        )
    return pd.DataFrame(rows)


def validation_sample(df: pd.DataFrame) -> pd.DataFrame:
    parsed_cols = list(AMOUNT_TARGETS) + list(MULTIPLIER_TARGETS)
    candidates = df[df[parsed_cols].notna().any(axis=1)].copy()
    parts = []
    conditions = [
        candidates["awarded_total_amount_num"].ge(500_000),
        candidates["claimed_total_amount_num"].ge(1_000_000),
        candidates["supported_punitive_amount_num"].notna(),
        candidates["amount_includes_expenses"].eq(1),
        candidates["claimed_total_amount_num"].notna() & candidates["awarded_total_amount_num"].notna(),
    ]
    for condition in conditions:
        part = candidates[condition].sample(n=min(20, int(condition.sum())), random_state=42) if int(condition.sum()) else candidates.iloc[0:0]
        parts.append(part)
    sample = pd.concat(parts).drop_duplicates("record_key")
    if len(sample) < 100:
        remain = candidates[~candidates["record_key"].isin(sample["record_key"])]
        sample = pd.concat([sample, remain.sample(n=min(100 - len(sample), len(remain)), random_state=42)])
    cols = [
        "record_key",
        "case_number",
        "origin_filename",
        "claimed_total_raw",
        "claimed_total_compensation_raw",
        "claimed_total_amount_num",
        "awarded_total_raw",
        "total_awarded_amount_raw",
        "awarded_total_amount_num",
        "claimed_punitive_amount_raw",
        "claimed_punitive_amount_num",
        "supported_punitive_amount_raw",
        "supported_punitive_amount_num",
        "amount_includes_expenses",
    ]
    return sample[cols].head(100)


def punitive_intensity_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variables = [
        ("claimed_punitive_amount_num", "claimed punitive amount"),
        ("claimed_punitive_multiplier_num", "claimed punitive multiplier"),
        ("claimed_multiplier_ge_3", "claimed multiplier >= 3"),
        ("claimed_multiplier_ge_5", "claimed multiplier >= 5"),
        ("supported_punitive_amount_num", "supported punitive amount"),
        ("supported_punitive_multiplier_num", "supported punitive multiplier"),
        ("supported_multiplier_ge_3", "supported multiplier >= 3"),
        ("supported_multiplier_ge_5", "supported multiplier >= 5"),
    ]
    for variable, label in variables:
        for post, treat, cell in [(0, 0, "pre_low"), (0, 1, "pre_high"), (1, 0, "post_low"), (1, 1, "post_high")]:
            sample = df[(df["post_20191101"] == post) & (df["treat_high"] == treat)]
            s = pd.to_numeric(sample[variable], errors="coerce").dropna()
            rows.append(
                {
                    "variable": variable,
                    "label": label,
                    "cell": cell,
                    "n": len(s),
                    "mean": s.mean() if len(s) else np.nan,
                    "median": s.median() if len(s) else np.nan,
                    "p75": s.quantile(0.75) if len(s) else np.nan,
                    "p90": s.quantile(0.90) if len(s) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def draw_amount_figure(df: pd.DataFrame, did: pd.DataFrame) -> None:
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(15.5, 8.4), facecolor="#F8FAFC")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1], wspace=0.16)
    ax_coef = fig.add_subplot(gs[0, 0])
    ax_table = fig.add_subplot(gs[0, 1])

    plot_order = [
        "请求惩罚性赔偿金额（log）",
        "请求惩罚性赔偿倍数",
        "请求达到5倍",
        "支持惩罚性赔偿金额（log）",
        "支持惩罚性赔偿倍数",
        "支持达到5倍",
        "判赔总额（log）",
        "判赔/请求比例",
    ]
    plot_df = did[did["label"].isin(plot_order)].copy()
    plot_df["label"] = pd.Categorical(plot_df["label"], categories=plot_order, ordered=True)
    plot_df = plot_df.sort_values("label", ascending=False).reset_index(drop=True)
    y = np.arange(len(plot_df))
    colors = np.where(plot_df["pvalue_did"] < 0.1, "#2563EB", "#94A3B8")
    ax_coef.axvline(0, color="#0F172A", linewidth=1.0)
    for idx, row in plot_df.iterrows():
        ax_coef.plot([row["ci_low"], row["ci_high"]], [idx, idx], color=colors[idx], linewidth=2.2)
        ax_coef.scatter(row["coef_did"], idx, color=colors[idx], s=54, zorder=3)
        label_x = min(max(row["ci_high"], row["coef_did"]) + 0.12, 3.15)
        ha = "right" if label_x >= 3.15 else "left"
        ax_coef.text(
            label_x,
            idx,
            f"β={row['coef_did']:.2f}, p={row['pvalue_did']:.3f}, n={int(row['nobs'])}",
            va="center",
            ha=ha,
            fontsize=8.7,
            color="#334155",
        )
    ax_coef.set_yticks(y)
    ax_coef.set_yticklabels(plot_df["label"], fontsize=10.5)
    ax_coef.set_xlabel("DID 估计值：政策后 × 高暴露案件", fontsize=10.5)
    ax_coef.set_title("A. 强度指标的 DID 估计", loc="left", fontsize=13.2, weight="bold", color="#0F172A")
    ax_coef.grid(axis="x", color="#E2E8F0")
    ax_coef.spines[["top", "right", "left"]].set_visible(False)
    ax_coef.tick_params(axis="y", length=0)

    high_pre = df[df["treat_high"].eq(1) & df["post_20191101"].eq(0)]
    high_post = df[df["treat_high"].eq(1) & df["post_20191101"].eq(1)]

    def summary_text(data: pd.Series, unit: str = "", statistic: str = "median") -> str:
        s = pd.to_numeric(data, errors="coerce").dropna()
        if len(s) == 0:
            return "NA"
        value = s.mean() if statistic == "mean" else s.median()
        if unit == "元":
            return f"{value/10000:.1f} 万元"
        if unit == "%":
            return f"{value*100:.1f}%"
        return f"{value:.1f}"

    rows = [
        ("请求惩罚性赔偿金额中位数", summary_text(high_pre["claimed_punitive_amount_num"], "元"), summary_text(high_post["claimed_punitive_amount_num"], "元")),
        ("请求惩罚性赔偿倍数中位数", summary_text(high_pre["claimed_punitive_multiplier_num"]), summary_text(high_post["claimed_punitive_multiplier_num"])),
        ("请求达到5倍比例", summary_text(high_pre["claimed_multiplier_ge_5"], "%", "mean"), summary_text(high_post["claimed_multiplier_ge_5"], "%", "mean")),
        ("支持惩罚性赔偿金额中位数", summary_text(high_pre["supported_punitive_amount_num"], "元"), summary_text(high_post["supported_punitive_amount_num"], "元")),
        ("支持惩罚性赔偿倍数中位数", summary_text(high_pre["supported_punitive_multiplier_num"]), summary_text(high_post["supported_punitive_multiplier_num"])),
        ("支持达到5倍比例", summary_text(high_pre["supported_multiplier_ge_5"], "%", "mean"), summary_text(high_post["supported_multiplier_ge_5"], "%", "mean")),
    ]
    ax_table.axis("off")
    ax_table.set_title("B. 高暴露案件修法前后强度变化", loc="left", fontsize=13.2, weight="bold", color="#0F172A", pad=16)
    ax_table.text(0.02, 0.92, "指标", fontsize=10.5, weight="bold", color="#334155", transform=ax_table.transAxes)
    ax_table.text(0.58, 0.92, "修法前", fontsize=10.5, weight="bold", color="#334155", ha="center", transform=ax_table.transAxes)
    ax_table.text(0.82, 0.92, "修法后", fontsize=10.5, weight="bold", color="#334155", ha="center", transform=ax_table.transAxes)
    for i, (label, pre, post) in enumerate(rows):
        y0 = 0.84 - i * 0.115
        face = "#FFFFFF" if i % 2 == 0 else "#F1F5F9"
        ax_table.add_patch(plt.Rectangle((0.0, y0 - 0.045), 0.98, 0.085, transform=ax_table.transAxes, facecolor=face, edgecolor="#E2E8F0", linewidth=0.5))
        ax_table.text(0.02, y0, label, fontsize=10.2, color="#0F172A", va="center", transform=ax_table.transAxes)
        ax_table.text(0.58, y0, pre, fontsize=10.2, color="#475569", va="center", ha="center", transform=ax_table.transAxes)
        ax_table.text(0.82, y0, post, fontsize=10.2, color="#0F172A", va="center", ha="center", weight="bold", transform=ax_table.transAxes)
    ax_table.text(
        0.02,
        0.12,
        "注：修法前后按裁判日期 2019-11-01 划分；“达到5倍”对应2019年修法新增的上限空间。\n支持端样本较少，主要用于说明法院端是否实际吸收高倍数请求。",
        fontsize=9.2,
        color="#64748B",
        transform=ax_table.transAxes,
        va="top",
    )

    fig.text(0.035, 0.955, "2019年商标法修法是否提高惩罚性赔偿强度？", fontsize=17.5, weight="bold", color="#0F172A")
    fig.text(
        0.035,
        0.925,
        "政策节点：2019-11-01；处理组：高暴露案件；主模型：法院层级固定效应 + 非处理控制变量 + HC1稳健标准误",
        fontsize=10.2,
        color="#64748B",
    )
    fig.tight_layout(rect=[0.03, 0.04, 0.985, 0.90])
    fig.savefig(FIG_OUT, dpi=200)
    plt.close(fig)


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in list(AMOUNT_TARGETS) + list(MULTIPLIER_TARGETS):
        rows.append({"variable": col, "parsed_n": int(df[col].notna().sum()), "coverage": df[col].notna().mean()})
    return pd.DataFrame(rows)


def write_audit(df: pd.DataFrame, desc: pd.DataFrame, did: pd.DataFrame, commit: str) -> None:
    coverage = coverage_table(df)
    top = coverage.sort_values("parsed_n", ascending=False)
    lines = [
        "# Stage 5b 金额清洗与赔偿强度扩展分析审计",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase5b_damage_amount_cleaning.py`",
        f"- 输入文件：`output/tables/analysis_dataset_clean.csv`",
        f"- 当前 git commit：`{commit}`",
        f"- 输入规模：{len(df)} 行，{df.shape[1]} 列",
        "",
        "## 清洗规则",
        "",
        "- 原始金额字段全部保留；数值结果写入新增 `_num` 字段。",
        "- 支持阿拉伯数字金额、逗号金额、`元`、`万元`、`万余元` 和常见中文大写金额。",
        "- 遮蔽值、无法判断、空值不猜测，标记为缺失。",
        "- 同一字段内出现明确“合计/共计/总计”等总额标记时，优先取总额后的金额，避免分项金额和合计金额重复计算。",
        "- 同一字段内没有总额标记但出现多个金额时，按可识别金额求和，并在 parse note 标记 `sum_n_amounts`；这适合课程展示，但正式正文前仍需人工复核。",
        "- 倍数区间或“一倍以上五倍以下”等表述取可识别上界，用于展示请求/支持倍数强度。",
        "",
        "## 修法目的与本阶段 DID 的含义",
        "",
        "- 2019 年修法直接改变两个强度参数：惩罚性赔偿倍数上限由 3 倍提高到 5 倍，法定赔偿上限由 300 万元提高到 500 万元。",
        "- 因此本阶段不把一般请求总额/一般判赔总额作为核心，而是优先观察惩罚性赔偿请求金额、请求倍数、支持金额、支持倍数，以及是否触及 5 倍。",
        "- 金额端 DID 使用与主模型一致的法院层级固定效应 + 非 treatment 控制变量 + HC1 标准误，估计政策后高暴露案件相对低暴露案件的赔偿强度变化。",
        "- 由于法院实际支持惩罚性赔偿金额和倍数样本较少，支持端倍数 DID 只作为课程展示和机制补充，不作为强因果主结论。",
        "",
        "## 解析覆盖率",
        "",
        "| variable | parsed n | coverage |",
        "|---|---:|---:|",
    ]
    for _, row in top.iterrows():
        lines.append(f"| {row['variable']} | {int(row['parsed_n'])} | {row['coverage']:.1%} |")
    lines.extend(
        [
            "",
            "## 关键描述统计",
            "",
            "| variable | n | median | p75 | p90 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in desc[desc["section"].eq("overall")].iterrows():
        lines.append(
            f"| {row['variable']} | {int(row['n'])} | {row['median']:.2f} | {row['p75']:.2f} | {row['p90']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 金额端 DID 扩展",
            "",
            "| 结果变量 | 变量组 | DID系数 | SE | p-value | n |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in did.iterrows():
        lines.append(
            f"| {row['label']} | {row['outcome_group']} | {row['coef_did']:.4f} | {row['se_did']:.4f} | {row['pvalue_did']:.4f} | {int(row['nobs'])} |"
        )
    lines.extend(
        [
            "",
            "## 惩罚性赔偿强度四格表",
            "",
            f"- 输出文件：`output/tables/table5f_punitive_intensity_summary.csv`",
            "- 该表按 pre/post × high/low 展示惩罚性赔偿请求金额、请求倍数、支持金额、支持倍数及 3 倍/5 倍触及率。",
            "",
            "## 人工抽检状态",
            "",
            "- 已生成抽检清单：`output/tables/table5g_amount_validation_sample.csv`，共 100 件，覆盖高额、惩罚性赔偿支持、含合理费用、请求-判赔配对等类型。",
            "- 本轮尚未逐件人工核验，因此金额端结果暂定位为课程展示和机制补充；正式论文正文使用前，应人工确认抽检准确率达到 90%。",
            "",
            "## 验收结论",
            "",
            "- 原始金额字段已保留：通过",
            "- `_num` 字段已有解析覆盖率统计：通过",
            "- 金额回归使用 log 金额和比例/阈值变量，没有只报告均值：通过",
            "- 人工抽检准确率尚待用户或后续 agent 逐件核验：未完全通过",
            "",
            "阶段 5b 结论：已完成可复现的课程展示版金额清洗与扩展分析；若严格按执行文档，仍需补人工抽检准确率后才算完全验收。",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    work = prepare_data(df)
    desc = descriptive_tables(work)
    did = fit_amount_did(work)
    intensity = punitive_intensity_summary(work)
    sample = validation_sample(work)

    OUT_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    work.to_csv(OUT_CLEAN, index=False, encoding="utf-8-sig")
    desc.to_csv(OUT_DESC, index=False, encoding="utf-8-sig")
    did.to_csv(OUT_DID, index=False, encoding="utf-8-sig")
    intensity.to_csv(OUT_INTENSITY, index=False, encoding="utf-8-sig")
    sample.to_csv(OUT_SAMPLE, index=False, encoding="utf-8-sig")
    draw_amount_figure(work, did)
    write_audit(work, desc, did, git_commit())
    print(f"Wrote {OUT_CLEAN.relative_to(ROOT)}")
    print(f"Wrote {OUT_DESC.relative_to(ROOT)}")
    print(f"Wrote {OUT_DID.relative_to(ROOT)}")
    print(f"Wrote {OUT_INTENSITY.relative_to(ROOT)}")
    print(f"Wrote {OUT_SAMPLE.relative_to(ROOT)}")
    print(f"Wrote {FIG_OUT.relative_to(ROOT)}")
    print(f"Wrote {AUDIT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
