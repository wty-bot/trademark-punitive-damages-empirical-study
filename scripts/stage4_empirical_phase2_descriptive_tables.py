# -*- coding: utf-8 -*-
"""Stage4 phase 2: descriptive statistics and four-cell DID tables.

Input:
    output/tables/analysis_dataset_clean.csv

Outputs:
    output/tables/stage2_*.csv
    docx/audits/stage2_descriptive_audit.md
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "output" / "tables" / "analysis_dataset_clean.csv"
TABLE_DIR = ROOT / "output" / "tables"
AUDIT_MD = ROOT / "docx" / "audits" / "stage2_descriptive_audit.md"

EVENT_ORDER = [
    "2018",
    "2019_pre",
    "2019_post",
    "2019_unknown",
    "2020",
    "2021",
    "2022",
    "2023",
    "2024",
    "2025+",
    "unknown",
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


def main_sample(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["treat_high"].isin([0, 1]) & df["post_20191101"].isin([0, 1])].copy()


def group_label(row: pd.Series) -> str:
    exposure = "high" if int(row["treat_high"]) == 1 else "low"
    period = "post" if int(row["post_20191101"]) == 1 else "pre"
    return f"{period}_{exposure}"


def four_cell_mean(df: pd.DataFrame, outcome: str, filter_label: str = "main_sample") -> pd.DataFrame:
    work = main_sample(df)
    work = work[work[outcome].notna()].copy()
    grouped = (
        work.groupby(["post_20191101", "treat_high"], dropna=False)
        .agg(n=(outcome, "size"), mean=(outcome, "mean"))
        .reset_index()
    )
    grouped["cell"] = grouped.apply(group_label, axis=1)
    grouped["outcome"] = outcome
    grouped["sample"] = filter_label
    order = {"pre_low": 0, "pre_high": 1, "post_low": 2, "post_high": 3}
    grouped["order"] = grouped["cell"].map(order)
    grouped = grouped.sort_values("order").drop(columns=["order"])

    means = dict(zip(grouped["cell"], grouped["mean"]))
    did = (
        (means.get("post_high", float("nan")) - means.get("pre_high", float("nan")))
        - (means.get("post_low", float("nan")) - means.get("pre_low", float("nan")))
    )
    did_row = {
        "post_20191101": "",
        "treat_high": "",
        "n": int(work[outcome].notna().sum()),
        "mean": did,
        "cell": "did",
        "outcome": outcome,
        "sample": filter_label,
    }
    return pd.concat([grouped, pd.DataFrame([did_row])], ignore_index=True)


def pre_segment_trend(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    work = df[
        df["treat_high"].isin([0, 1])
        & df["time_bin_event"].isin(["2018", "2019_pre"])
        & df[outcome].notna()
    ].copy()
    grouped = (
        work.groupby(["time_bin_event", "treat_high"])
        .agg(n=(outcome, "size"), mean=(outcome, "mean"))
        .reset_index()
    )
    pivot = grouped.pivot(index="time_bin_event", columns="treat_high", values="mean")
    n_pivot = grouped.pivot(index="time_bin_event", columns="treat_high", values="n")
    rows = []
    for label in ["2018", "2019_pre"]:
        high_mean = pivot.get(1, pd.Series(dtype=float)).get(label, pd.NA)
        low_mean = pivot.get(0, pd.Series(dtype=float)).get(label, pd.NA)
        high_n = n_pivot.get(1, pd.Series(dtype=float)).get(label, 0)
        low_n = n_pivot.get(0, pd.Series(dtype=float)).get(label, 0)
        rows.append(
            {
                "outcome": outcome,
                "time_bin_event": label,
                "high_n": int(high_n) if pd.notna(high_n) else 0,
                "high_mean": high_mean,
                "low_n": int(low_n) if pd.notna(low_n) else 0,
                "low_mean": low_mean,
                "high_minus_low": high_mean - low_mean
                if pd.notna(high_mean) and pd.notna(low_mean)
                else pd.NA,
            }
        )
    return pd.DataFrame(rows)


def table_d1(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"panel": "overall", "category": "all_rows", "n": len(df)},
        {"panel": "overall", "category": "main_high_low_with_policy_time", "n": len(main_sample(df))},
    ]
    for value, count in df["exposure_group"].value_counts(dropna=False).items():
        rows.append({"panel": "exposure_group", "category": value, "n": int(count)})
    for value, count in df["post_20191101"].value_counts(dropna=False).items():
        rows.append({"panel": "post_20191101", "category": value, "n": int(count)})
    for value, count in df["time_bin_event"].value_counts(dropna=False).reindex(EVENT_ORDER, fill_value=0).items():
        rows.append({"panel": "time_bin_event", "category": value, "n": int(count)})
    for value, count in df["court_level"].value_counts(dropna=False).items():
        rows.append({"panel": "court_level", "category": value, "n": int(count)})
    four = main_sample(df).groupby(["post_20191101", "treat_high"]).size().reset_index(name="n")
    for _, row in four.iterrows():
        rows.append(
            {
                "panel": "four_cell",
                "category": group_label(row),
                "n": int(row["n"]),
            }
        )
    return pd.DataFrame(rows)


def table_d5_damage_method(df: pd.DataFrame) -> pd.DataFrame:
    work = main_sample(df)
    grouped = (
        work.groupby(["post_20191101", "treat_high", "damage_method"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    totals = grouped.groupby(["post_20191101", "treat_high"])["n"].transform("sum")
    grouped["share"] = grouped["n"] / totals
    grouped["cell"] = grouped.apply(group_label, axis=1)
    return grouped[["cell", "post_20191101", "treat_high", "damage_method", "n", "share"]]


def table_d6_calculation_base_gate(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["no_calculation_base_denial"] = (
        work["punitive_denial_reason_main"].fillna("").astype(str).eq("no_calculation_base")
    ).astype(int)
    work["no_calculation_base_or_base_unavailable"] = (
        (work["no_calculation_base_denial"] == 1)
        | (pd.to_numeric(work["calculation_base_available_clean"], errors="coerce") == 0)
    ).astype(int)
    claimed = work[pd.to_numeric(work["punitive_claimed_clean"], errors="coerce") == 1].copy()
    rows = []
    for sample_name, sample_df in [("all_cases", work), ("punitive_claimed_only", claimed)]:
        crosstab = (
            sample_df.groupby(
                [
                    "calculation_base_available_clean",
                    "proof_difficulty_gate_clean",
                    "no_calculation_base_denial",
                ],
                dropna=False,
            )
            .size()
            .rename("n")
            .reset_index()
        )
        crosstab["sample"] = sample_name
        rows.append(crosstab)
    return pd.concat(rows, ignore_index=True)


def table_d7_plaintiff_rank(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["plaintiff_rank_name"] = work["plaintiff_key"].fillna(work["plaintiff_names"]).fillna("")
    grouped = (
        work.groupby("plaintiff_rank_name", dropna=False)
        .agg(
            n=("record_key", "size"),
            high_share=("treat_high", "mean"),
            punitive_claim_rate=("punitive_claimed_clean", "mean"),
            punitive_support_rate=("punitive_supported_clean", "mean"),
        )
        .reset_index()
        .sort_values(["n", "plaintiff_rank_name"], ascending=[False, True])
        .head(50)
    )
    return grouped


def validate_means(*tables: pd.DataFrame) -> list[str]:
    problems = []
    for table in tables:
        for col in [c for c in table.columns if "mean" in c or c == "share"]:
            values = pd.to_numeric(table[col], errors="coerce").dropna()
            bad = values[(values < -1e-9) | (values > 1 + 1e-9)]
            if not bad.empty:
                problems.append(f"{col} has values outside [0,1]")
    return problems


def write_csv(name: str, df: pd.DataFrame) -> Path:
    path = TABLE_DIR / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def fmt_pct(value: object) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value) * 100:.1f}%"


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")

    d1 = table_d1(df)
    d2 = four_cell_mean(df, "punitive_claimed_clean")
    d3 = four_cell_mean(df, "punitive_supported_clean")
    d3_cond = four_cell_mean(
        df[pd.to_numeric(df["punitive_claimed_clean"], errors="coerce") == 1].copy(),
        "punitive_supported_clean",
        "punitive_claimed_only",
    )
    d4 = four_cell_mean(
        df[pd.to_numeric(df["punitive_claimed_clean"], errors="coerce") == 1].copy(),
        "proof_difficulty_gate_clean",
        "punitive_claimed_only",
    )
    d5 = table_d5_damage_method(df)
    d6 = table_d6_calculation_base_gate(df)
    d7 = table_d7_plaintiff_rank(df)
    p01_pre = pre_segment_trend(df, "punitive_claimed_clean")
    p02_pre = pre_segment_trend(df, "punitive_supported_clean")

    problems = validate_means(d2, d3, d3_cond, d4, d5, p01_pre, p02_pre)
    if problems:
        raise SystemExit("; ".join(problems))

    outputs = [
        write_csv("stage2_table_d1_sample_distribution.csv", d1),
        write_csv("stage2_table_d2_p01_four_cell_did.csv", d2),
        write_csv("stage2_table_d3_p02_four_cell_did.csv", d3),
        write_csv("stage2_table_d3b_p02_conditional_support_four_cell_did.csv", d3_cond),
        write_csv("stage2_table_d4_p04_gate_four_cell_claimed_only.csv", d4),
        write_csv("stage2_table_d5_damage_method_four_cell_distribution.csv", d5),
        write_csv("stage2_table_d6_calculation_base_gate_crosstab.csv", d6),
        write_csv("stage2_table_d7_top_plaintiffs.csv", d7),
        write_csv("stage2_p01_pre_segment_trend.csv", p01_pre),
        write_csv("stage2_p02_pre_segment_trend.csv", p02_pre),
    ]

    p01_did = float(d2.loc[d2["cell"].eq("did"), "mean"].iloc[0])
    p02_did = float(d3.loc[d3["cell"].eq("did"), "mean"].iloc[0])
    p04_did = float(d4.loc[d4["cell"].eq("did"), "mean"].iloc[0])
    d6_claimed = d6[d6["sample"].eq("punitive_claimed_only")]
    no_base_n = int(
        d6_claimed.loc[d6_claimed["no_calculation_base_denial"].eq(1), "n"].sum()
    )
    proof_gate_n = int(
        d6_claimed.loc[pd.to_numeric(d6_claimed["proof_difficulty_gate_clean"], errors="coerce").eq(1), "n"].sum()
    )
    claimed_n = int((pd.to_numeric(df["punitive_claimed_clean"], errors="coerce") == 1).sum())

    audit = [
        "# Stage 2 描述性统计与四格均值审计",
        "",
        f"- 运行脚本：`scripts/stage4_empirical_phase2_descriptive_tables.py`",
        f"- 输入文件：`output/tables/analysis_dataset_clean.csv`",
        f"- 当前 git commit：`{safe_git_commit()}`",
        f"- 输入规模：{len(df)} 行，{len(df.columns)} 列",
        "",
        "## 输出文件",
        "",
    ]
    audit.extend(f"- `{path.relative_to(ROOT).as_posix()}`" for path in outputs)
    audit.extend(
        [
            "",
            "## 核心结果速览",
            "",
            f"- p01 请求率普通四格 DID：{p01_did:.4f}（{p01_did * 100:.2f} 个百分点）",
            f"- p02 支持率普通四格 DID：{p02_did:.4f}（{p02_did * 100:.2f} 个百分点）",
            f"- p04 证明/计算门槛变量普通四格 DID（限定 p01=1）：{p04_did:.4f}（{p04_did * 100:.2f} 个百分点）",
            f"- p01=1 样本数：{claimed_n}",
            f"- p01=1 中 `no_calculation_base` 作为拒绝主因的案件数：{no_base_n}",
            f"- p01=1 中 `proof_difficulty_gate=1` 的案件数：{proof_gate_n}",
            "",
            "## p01 政策前分段趋势",
            "",
            "| time_bin_event | high_n | high_mean | low_n | low_mean | high-low |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in p01_pre.iterrows():
        audit.append(
            f"| {row['time_bin_event']} | {row['high_n']} | {fmt_pct(row['high_mean'])} | {row['low_n']} | {fmt_pct(row['low_mean'])} | {fmt_pct(row['high_minus_low'])} |"
        )
    audit.extend(
        [
            "",
            "## p02 政策前分段趋势",
            "",
            "| time_bin_event | high_n | high_mean | low_n | low_mean | high-low |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in p02_pre.iterrows():
        audit.append(
            f"| {row['time_bin_event']} | {row['high_n']} | {fmt_pct(row['high_mean'])} | {row['low_n']} | {fmt_pct(row['low_mean'])} | {fmt_pct(row['high_minus_low'])} |"
        )
    audit.extend(
        [
            "",
            "## 验收结论",
            "",
            "- p01 请求率已同时报告普通四格 DID 和政策前分段趋势：通过",
            "- p02 支持率已报告政策前分段趋势：通过",
            "- p03/p04 机制表已输出计算基数与证明门槛交叉表：通过",
            "- 均值/比例列均位于 [0,1] 区间：通过",
        ]
    )

    AUDIT_MD.write_text("\n".join(audit) + "\n", encoding="utf-8")

    print(f"Input: {INPUT_CSV} ({len(df)} rows, {len(df.columns)} columns)")
    print(f"Outputs: {len(outputs)} tables")
    print(f"Audit: {AUDIT_MD}")
    print(f"p01 DID: {p01_did:.4f}")
    print(f"p02 DID: {p02_did:.4f}")
    print("Validation: PASS")


if __name__ == "__main__":
    main()
