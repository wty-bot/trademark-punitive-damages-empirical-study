from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "output" / "tables"
FIG_DIR = ROOT / "output" / "figures" / "academic_report"
REPORT_PATH = ROOT / "docx" / "reports" / "商标法惩罚性赔偿实证研究最终报告.md"


def stars(p):
    p = float(p)
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def coef_se(coef, se, p):
    return f"{float(coef):.4f}{stars(p)}", f"({float(se):.4f})"


def md_table(headers, rows):
    align = ["---"] + ["---:" for _ in headers[1:]]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    out.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)
    return "\n".join(out)


def read_csv(name):
    return pd.read_csv(TABLE_DIR / name)


def make_figures():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    main = read_csv("table4_did_main.csv")
    amount = read_csv("table5e_amount_did_extension.csv")
    p01 = main[(main["outcome"] == "punitive_claimed_clean") & (main["is_main"] == 1)].iloc[0]
    p02 = main[(main["outcome"] == "punitive_supported_clean") & (main["is_main"] == 1)].iloc[0]
    p03 = amount[amount["outcome"] == "log_awarded_total"].iloc[0]
    labels = ["请求端\n是否主张", "支持端\n是否支持/适用", "赔偿端\n判赔总额log"]
    coefs = [p01.coef_did, p02.coef_did, p03.coef_did]
    lows = [p01.ci_low_did, p02.ci_low_did, p03.ci_low]
    highs = [p01.ci_high_did, p02.ci_high_did, p03.ci_high]
    y = range(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=220)
    ax.axvline(0, color="0.35", lw=1)
    ax.errorbar(coefs, y, xerr=[[c - l for c, l in zip(coefs, lows)], [h - c for c, h in zip(coefs, highs)]],
                fmt="o", color="0.15", ecolor="0.35", capsize=4, lw=1.4)
    ax.set_yticks(list(y), labels)
    ax.set_xlabel("DID 系数及 95% 置信区间")
    ax.set_title("基准 DID 估计结果", pad=10)
    ax.grid(axis="x", color="0.88", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_main_did_coefficients.png", bbox_inches="tight")
    plt.close(fig)

    dyn = read_csv("stage4_phase9_dynamic_did_event_coefficients.csv")
    periods = ["2018", "2019_post", "2020", "2021", "2022", "2023", "2024", "2025"]
    period_labels = ["2018", "2019后", "2020", "2021", "2022", "2023", "2024", "2025"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), dpi=220, sharex=True)
    specs = [
        ("p01_request_rate", "请求端：是否主张惩罚性赔偿"),
        ("p02_support_rate", "支持端：是否支持/适用惩罚性赔偿"),
        ("p03_damage_intensity", "赔偿端：判赔总额 log"),
    ]
    for ax, (outcome, title) in zip(axes, specs):
        sub = dyn[(dyn["outcome"] == outcome) & (dyn["event_period"].isin(periods))].copy()
        sub["event_period"] = pd.Categorical(sub["event_period"], periods, ordered=True)
        sub = sub.sort_values("event_period")
        x = list(range(len(sub)))
        ax.axhline(0, color="0.35", lw=1)
        ax.errorbar(x, sub["coef"], yerr=[sub["coef"] - sub["ci_low"], sub["ci_high"] - sub["coef"]],
                    fmt="o-", color="0.15", ecolor="0.45", capsize=3, lw=1.2, ms=4)
        ax.set_ylabel("系数")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(range(len(period_labels)), period_labels)
    axes[-1].set_xlabel("事件期（基期为2019年政策前）")
    fig.suptitle("动态 DID 估计结果", y=0.995, fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_dynamic_did_three_dimensions.png", bbox_inches="tight")
    plt.close(fig)

    ident = read_csv("stage4_phase6_three_dimension_identification_checks.csv")
    node = ident[ident["check_id"] == "C2"].copy()
    node["order"] = node["dimension"].map({"请求端": 0, "支持端": 1, "赔偿端": 2})
    node = node.sort_values("order")
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=220)
    ax.axvline(0, color="0.35", lw=1)
    ax.errorbar(node["coef"], range(len(node)), xerr=[node["coef"] - node["ci_low"], node["ci_high"] - node["coef"]],
                fmt="o", color="0.15", ecolor="0.35", capsize=4, lw=1.4)
    ax.set_yticks(range(len(node)), [f"{d}\n{l}" for d, l in zip(node["dimension"], node["label"])])
    ax.set_xlabel("2021 司法解释节点系数及 95% 置信区间")
    ax.set_title("2021 年司法解释强化节点检验", pad=10)
    ax.grid(axis="x", color="0.88", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_2021_judicial_interpretation_node.png", bbox_inches="tight")
    plt.close(fig)


def build_report():
    main = read_csv("table4_did_main.csv")
    amount = read_csv("table5e_amount_did_extension.csv")
    dyn = read_csv("stage4_phase9_dynamic_did_event_coefficients.csv")
    ident = read_csv("stage4_phase6_three_dimension_identification_checks.csv")
    robust = read_csv("stage4_phase7_three_dimension_robustness_checks.csv")
    dist = read_csv("stage2_table_d1_sample_distribution.csv")
    mech = read_csv("table5_mechanism_did.csv")

    def dist_n(panel, category):
        row = dist[(dist["panel"] == panel) & (dist["category"].astype(str) == category)]
        return int(row.iloc[0]["n"]) if len(row) else ""

    p01 = main[(main["outcome"] == "punitive_claimed_clean") & (main["is_main"] == 1)].iloc[0]
    p02 = main[(main["outcome"] == "punitive_supported_clean") & (main["is_main"] == 1)].iloc[0]
    p03 = amount[amount["outcome"] == "log_awarded_total"].iloc[0]
    p03r = amount[amount["outcome"] == "award_to_claim_ratio"].iloc[0]

    table1 = md_table(
        ["表1 样本结构与核心变量", "数值"],
        [
            ["全部结构化样本", dist_n("overall", "all_rows")],
            ["可进入高低暴露与政策前后比较的主样本", dist_n("overall", "main_high_low_with_policy_time")],
            ["高暴露案件", dist_n("exposure_group", "high_exposure")],
            ["低暴露案件", dist_n("exposure_group", "low_exposure")],
            ["政策前样本（2018年与2019年政策前）", dist_n("post_20191101", "0.0")],
            ["政策后样本（2019年11月1日及以后）", dist_n("post_20191101", "1.0")],
            ["基准请求端回归样本量", int(p01.nobs)],
            ["基准支持端回归样本量", int(p02.nobs)],
            ["基准赔偿端回归样本量", int(p03.nobs)],
        ],
    )

    c1, s1 = coef_se(p01.coef_did, p01.se_did, p01.pvalue_did)
    c2, s2 = coef_se(p02.coef_did, p02.se_did, p02.pvalue_did)
    c3, s3 = coef_se(p03.coef_did, p03.se_did, p03.pvalue_did)
    c4, s4 = coef_se(p03r.coef_did, p03r.se_did, p03r.pvalue_did)
    table2 = md_table(
        ["表2 基准 DID 回归结果", "(1)", "(2)", "(3)", "(4)"],
        [
            ["因变量", "是否主张惩罚性赔偿", "是否支持/适用惩罚性赔偿", "log(1+判赔总额)", "判赔/请求比例"],
            ["High × Post", c1, c2, c3, c4],
            ["", s1, s2, s3, s4],
            ["样本量", int(p01.nobs), int(p02.nobs), int(p03.nobs), int(p03r.nobs)],
            ["R²", f"{p01.r2:.4f}", f"{p02.r2:.4f}", "0.5354", "0.0315"],
            ["法院层级固定效应", "是", "是", "是", "是"],
            ["控制变量", "是", "是", "是", "是"],
            ["标准误", "HC1", "HC1", "HC1", "HC1"],
        ],
    )

    dyn_rows = []
    for period in ["2018", "2019_post", "2020", "2021", "2022", "2023", "2024", "2025"]:
        label = {"2019_post": "2019政策后"}.get(period, period)
        row = [label]
        se_row = [""]
        for outcome in ["p01_request_rate", "p02_support_rate", "p03_damage_intensity"]:
            r = dyn[(dyn["outcome"] == outcome) & (dyn["event_period"] == period)].iloc[0]
            c, s = coef_se(r.coef, r.se, r.pvalue)
            row.append(c)
            se_row.append(s)
        dyn_rows.extend([row, se_row])
    dyn_rows.extend([
        ["基期", "2019政策前", "2019政策前", "2019政策前"],
        ["样本量", 2500, 2504, 2380],
        ["法院层级固定效应", "是", "是", "是"],
        ["控制变量", "是", "是", "是"],
    ])
    table3 = md_table(["表3 动态 DID 回归结果", "(1) 请求端", "(2) 支持端", "(3) 赔偿端"], dyn_rows)

    ident_rows = []
    for cid, name in [("C1", "平行趋势检验"), ("C3", "无预期效应检验"), ("C2", "2021司法解释节点")]:
        row = [name]
        se_row = [""]
        n_row = ["样本量"]
        for dim in ["请求端", "支持端", "赔偿端"]:
            r = ident[(ident["check_id"] == cid) & (ident["dimension"] == dim)].iloc[0]
            c, s = coef_se(r.coef, r.se, r.pvalue)
            row.append(c)
            se_row.append(s)
            n_row.append(int(r.get("nobs", 0)) if "nobs" in ident.columns and pd.notna(r.get("nobs", None)) else "")
        ident_rows.extend([row, se_row])
    ident_rows.extend([
        ["法院层级固定效应", "是", "是", "是"],
        ["控制变量", "是", "是", "是"],
        ["标准误", "HC1", "HC1", "HC1"],
    ])
    table4 = md_table(["表4 识别假设检验结果", "(1) 请求端", "(2) 支持端", "(3) 赔偿端"], ident_rows)

    keep_rob = [
        ("R1", "窄窗口2018—2021"),
        ("R2", "排除2019年"),
        ("R3a", "2019年全部视为政策前"),
        ("R3b", "2019年全部视为政策后"),
        ("R4", "模糊组并入低暴露"),
        ("R5", "模糊组并入高暴露"),
        ("R6", "仅H1定义高暴露"),
        ("R7", "仅H2+H3定义高暴露"),
        ("R8", "排除高频原告"),
        ("R9", "加入省份固定效应"),
    ]
    rob_rows = []
    for rid, name in keep_rob:
        sub = robust[robust["robustness_id"] == rid]
        if sub.empty:
            continue
        row = [name]
        se_row = [""]
        for dim in ["请求端", "支持端", "赔偿端"]:
            r = sub[sub["dimension"] == dim].iloc[0]
            c, s = coef_se(r.coef, r.se, r.pvalue)
            row.append(c)
            se_row.append(s)
        rob_rows.extend([row, se_row])
    rob_rows.extend([
        ["法院层级固定效应", "是", "是", "是"],
        ["控制变量", "是", "是", "是"],
        ["标准误", "HC1", "HC1", "HC1"],
    ])
    table5 = md_table(["表5 稳健性检验结果", "(1) 请求端", "(2) 支持端", "(3) 赔偿端"], rob_rows)

    amt_rows = []
    for _, r in amount.iterrows():
        c, s = coef_se(r.coef_did, r.se_did, r.pvalue_did)
        amt_rows.extend([[r.label, c], ["", s]])
    table_a1 = md_table(["附录表A1 金额端扩展回归", "High × Post"], amt_rows)

    poll_rows = []
    for cid in ["C4a", "C4b", "C5a", "C5b"]:
        sub = ident[ident["check_id"] == cid]
        for check_name in sub["check_name"].drop_duplicates():
            ss = sub[sub["check_name"] == check_name]
            row = [check_name]
            se_row = [""]
            for dim in ["请求端", "支持端", "赔偿端"]:
                r = ss[ss["dimension"] == dim].iloc[0]
                c, s = coef_se(r.coef, r.se, r.pvalue)
                row.append(c)
                se_row.append(s)
            poll_rows.extend([row, se_row])
    table_a2 = md_table(["附录表A2 对照组污染压力测试", "请求端", "支持端", "赔偿端"], poll_rows)

    mech_main = mech[mech["model"] == "main_court_fe_hc1"]
    mech_rows = []
    for _, r in mech_main.iterrows():
        c, s = coef_se(r.coef_did, r.se_did, r.pvalue_did)
        mech_rows.extend([[r.label, c, int(r.nobs)], ["", s, ""]])
    table_a3 = md_table(["附录表A3 门槛机制回归", "High × Post", "样本量"], mech_rows)

    text = f"""# 商标法惩罚性赔偿制度实施效果的实证研究

## 摘要

2019年修正后的《中华人民共和国商标法》将恶意侵犯商标专用权且情节严重情形下的惩罚性赔偿倍数上限由三倍提高至五倍，并同步提高法定赔偿上限。本文以2018—2025年全国公开一审商标侵权民事裁判文书为样本，采用差异暴露双重差分设计，考察修法后惩罚性赔偿制度是否进入司法实践，以及这一变化具体体现于诉讼请求、法院支持和赔偿强度中的哪一环节。本文将更接近惩罚性赔偿规范适用情形的案件界定为高暴露案件，将缺乏相关触发特征的案件界定为低暴露案件，并比较两类案件在2019年11月1日修法施行前后的差异化变化。

研究发现，修法后高暴露案件中原告明确主张惩罚性赔偿的概率相对提高0.1127，达到10%水平上的边际显著；法院支持或实际适用惩罚性赔偿的概率提高0.0293，但未达到常规显著性水平。与此相比，赔偿端变化更为稳定：以`log(1+判赔总额)`衡量的赔偿强度DID系数为0.6831，在1%水平上显著；判赔/请求比例系数为0.0923，在5%水平上显著。动态DID进一步显示，赔偿端在2019年政策后至2025年各期均为正且达到常规显著性水平，而请求端和支持端主要在后期年份或2021年司法解释节点后表现得更清楚。平行趋势检验和无预期效应检验未发现政策前显著差异化变化；污染压力测试表明，请求端结果存在同原告和同省同年层面的扩散特征，赔偿端在相关压力测试中仍较稳定。

本文认为，2019年商标法修法的实践效果并不应简单理解为法院惩罚性赔偿支持率的同步大幅上升。更准确的解释是：法定赔偿强度提高后，诉讼请求端出现一定扩张，但这种扩张在2019年修法当下并不强烈稳定；2021年司法解释进一步细化故意、情节严重、计算基数与倍数规则后，诉讼意愿和部分支持端变化更加清楚；修法目的则更稳定地体现为赔偿金额强度的提升。与此同时，法院适用惩罚性赔偿的证明和计算门槛并未明显放宽，举证困难仍是制度落地的重要约束。

**关键词：** 商标法；惩罚性赔偿；双重差分；差异暴露；司法解释；赔偿强度

## 一、引言

惩罚性赔偿制度在知识产权救济体系中具有补偿和威慑双重功能。相较于一般补偿性赔偿，惩罚性赔偿并不只是填补权利人已经遭受的损失，还试图通过提高侵权人的预期责任抑制故意侵权、重复侵权和规模化侵权。商标侵权案件中常见的侵权获利隐蔽、销售链条分散、权利人举证成本高等问题，使一般赔偿规则容易面临威慑不足。2019年《商标法》修正将惩罚性赔偿倍数上限由三倍提高到五倍，并将法定赔偿上限由三百万元提高到五百万元，正是在这一制度背景下强化侵权责任强度。

但是，规范文本中的赔偿强度提高并不当然等同于司法实践中的制度实现。惩罚性赔偿能否进入实践，至少可能表现为三个不同环节的变化：第一，权利人是否更愿意在诉讼请求中明确提出惩罚性赔偿；第二，法院是否更容易明确支持或实际适用惩罚性赔偿；第三，即使法院没有明显增加“惩罚性赔偿”标签的适用，判赔金额是否体现出更强的赔偿强度。将制度效果仅等同于支持率上升，会低估法律修改对金额端的影响；将金额上升直接等同于惩罚性赔偿全面适用，也会忽视法院仍需审查恶意、情节严重、计算基数和证明责任。

本文的研究问题是：2019年商标法修法后，惩罚性赔偿制度是否在请求端、支持端和赔偿端留下可观察的司法实践痕迹？如果三端表现不同步，这种不同步如何理解？为回答这一问题，本文构建2018—2025年公开一审商标侵权裁判文书样本，使用差异暴露双重差分方法，将更接近惩罚性赔偿适用条件的高暴露案件与低暴露案件进行比较。本文并不将低暴露案件理解为完全没有受到修法影响的对照组，而是将其作为相对低暴露的比较组，识别高暴露案件在同一制度冲击下是否出现更强反应。

本文的边际贡献在于：第一，将惩罚性赔偿制度效果拆解为请求端、支持端和赔偿端三条并列结果线，避免用单一支持率评价复杂制度变化。第二，在全国统一修法背景下采用差异暴露设计，将“更可能适用惩罚性赔偿的案件是否出现更强反应”作为识别对象。第三，将平行趋势检验、无预期效应检验、2021年司法解释节点、对照组污染压力测试和稳健性检验纳入同一经验框架，使结论既有结果强度，也有解释边界。

## 二、文献综述与制度背景

既有惩罚性赔偿研究通常从规范功能和司法适用两个层面展开。规范功能层面，惩罚性赔偿被用来提高故意侵权和重复侵权的责任成本，弥补单纯补偿性赔偿在威慑上的不足。司法适用层面，研究更关注法院如何认定故意、情节严重、损失或获利计算基础，以及惩罚性赔偿与法定赔偿之间的关系。知识产权领域的惩罚性赔偿尤其依赖证据基础：如果权利人难以证明侵权规模、获利数额或可参照许可费，法院即使认可侵权行为严重，也可能无法直接按惩罚性赔偿规则计算金额。

方法上，本文属于法律制度变迁的经验评估。双重差分方法要求研究者比较政策前后不同组别的差异化变化，并特别关注政策前趋势、标准误估计、动态效应和对照组污染等问题[1-3]。在全国统一修法场景下，所有案件都处于同一法律文本变化之中，研究对象并不是“是否被政策处理”，而是不同案件对同一制度信号的暴露强度不同。因此，本文使用差异暴露设计：高暴露案件更接近惩罚性赔偿规范适用场景，理论上应当对制度强化更敏感；低暴露案件则作为相对比较组。

此外，若低暴露案件受到同一原告诉讼模板或同一地区司法环境的影响，传统稳定单元处理假设可能受到挑战。一般干扰和外溢DID研究提醒，在存在外溢时，比较组不再是完全干净的反事实，研究者应当显式检查外溢或污染，并据此收窄估计解释[4-6]。本文的同原告污染和同省同年污染压力测试正是基于这一考虑。

## 三、研究设计

### （一）基准模型

本文基准模型如下：

```text
Y_i = β0 + β1(High_i × Post_i) + β2High_i + β3Post_i + γX_i + δCourt_i + ε_i
```

其中，`High_i`表示案件是否属于高暴露组，`Post_i`表示裁判日期是否位于2019年11月1日及以后，`X_i`包括合法来源抗辩、文书长度对数和说理长度对数，`δCourt_i`为法院层级固定效应。核心系数`β1`表示修法后高暴露案件相对于低暴露案件的额外变化。请求端和支持端采用线性概率模型，系数可解释为概率变化；赔偿端以`log(1+判赔总额)`和判赔/请求比例衡量金额强度。

本文没有将构成高暴露分组的触发事实再放入基准模型右侧控制变量。原因是，高暴露本身就是由这些事实特征构造的处理强度指标；若再将其组成部分机械控制，反而会把本文希望识别的差异暴露剥离掉。相应地，本文通过替代高暴露定义、排除高频原告、加入省份固定效应等稳健性检验来评估结果是否依赖某一具体分组方式。

### （二）动态模型与时间节点检验

基准DID只能给出政策后的平均差异化变化，不能说明效果是否在2019年施行当季立即出现，或是否随司法解释进一步释放。因此，本文进一步估计动态DID模型，以2019年政策前为基期，分别估计2018年、2019年政策后、2020年至2025年各事件期与高暴露组的交互项。动态模型用于回答两个问题：一是政策前是否已经存在显著差异化变化；二是政策后效果如何随时间展开。

同时，本文使用控制中断时间序列作为补充。中断时间序列适合考察制度节点前后季度层面的水平变化和趋势变化[7-8]。由于本文主识别仍是案件层面的高低暴露比较，季度模型不替代基准DID，而是用于观察2019年修法和2021年司法解释节点是否对应更清楚的时间结构。

### （三）识别风险与检验安排

本文重点处理四类识别风险。第一，平行趋势风险：如果高暴露组在政策前已经相对于低暴露组发生变化，则基准DID可能混入既有趋势。第二，预期效应风险：2019年4月23日修法通过后至11月1日施行前，诉讼主体可能提前调整行为。第三，后续制度节点风险：2021年司法解释细化适用规则，可能改变制度释放路径。第四，对照组污染风险：低暴露案件可能受到同一原告诉讼模板或同省同年制度环境影响。本文在结果部分逐一报告这些检验。

## 四、数据来源、样本与变量

本文样本来自全国公开一审商标侵权民事裁判文书。经文书转换、结构化抽取、变量提取和清洗后，形成2018—2025年案件层面数据。核心变量包括：请求端`p01`，即原告是否明确主张惩罚性赔偿；支持端`p02`，即法院是否支持或实际适用惩罚性赔偿；赔偿端`p03`，主要使用`log(1+判赔总额)`和判赔/请求比例；门槛端`p04`，用于描述未支持惩罚性赔偿时涉及的证明困难、计算基数不足、法定赔偿吸收等问题。

{table1}

注：表中“主样本”指可识别高低暴露分组和政策前后状态的案件。不同回归因变量存在缺失差异，因此各列样本量不完全一致。

## 五、基准结果

表2报告基准DID结果。第（1）列显示，请求端`High × Post`系数为0.1127，在10%水平上边际显著。这意味着，在控制法院层级和非处理性控制变量后，修法后高暴露案件中原告明确主张惩罚性赔偿的概率相对于低暴露案件额外提高约11.3个百分点。这个结果说明，法定强度提高对诉讼请求策略产生了影响，但其统计显著性并不强，不能表述为所有规格下都稳定强显著。

第（2）列显示，支持端系数为0.0293，方向为正但不显著。其统计含义是：提高惩罚性赔偿的法定强度，并不必然带来法院更容易贴上惩罚性赔偿标签。法院仍需审查恶意、情节严重、赔偿计算基础和举证充分性，因此支持端可能比请求端更谨慎。

第（3）和第（4）列显示，赔偿端结果更强。`log(1+判赔总额)`系数为0.6831，在1%水平上显著；判赔/请求比例系数为0.0923，在5%水平上显著。这说明修法效果更稳定地体现为金额强度提高，而不是仅体现为法院明确支持惩罚性赔偿的频率上升。

{table2}

注：括号内为HC1稳健标准误。*、**、***分别表示p<0.10、p<0.05、p<0.01。控制变量包括合法来源抗辩、文书长度对数和说理长度对数。

![图1 基准 DID 估计结果](../../../output/figures/academic_report/fig1_main_did_coefficients.png)

图1 基准 DID 估计结果。注：点为系数估计值，横线为95%置信区间。

## 六、动态效应与时间机制

表3报告动态DID结果。请求端在2019年政策后和2020年并未显著上升，2021年后系数转正，到2024年达到0.2210并在10%水平上边际显著。支持端整体更弱，仅2024年达到5%显著。赔偿端则明显不同：2019年政策后、2020年、2021年、2022年、2023年、2024年和2025年的系数均为正，并且均达到5%或1%显著性水平。该结果说明，赔偿金额强度的提高不是单一年份偶然现象，而是政策后持续存在的变化。

{table3}

注：括号内为HC1稳健标准误。*、**、***分别表示p<0.10、p<0.05、p<0.01。基期为2019年政策前。

![图2 动态 DID 估计结果](../../../output/figures/academic_report/fig2_dynamic_did_three_dimensions.png)

图2 动态 DID 估计结果。注：点为各事件期系数，竖线为95%置信区间，基期为2019年政策前。

动态结果的制度含义是：2019年修法并未在施行当季立即强烈刺激诉讼意愿，也没有立即带来法院明确适用惩罚性赔偿概率的稳定上升。请求端和支持端更像是在制度信号进入诉讼策略和裁判规则后逐步释放。与此相比，赔偿端从政策后早期开始就较为稳定，说明法定强度提高更直接地进入了赔偿金额确定过程。

2021年司法解释节点进一步支持这一理解。2021年3月3日施行的司法解释对故意、情节严重、计算基数和倍数确定作出更具体规定。表4中的2021节点结果显示，请求端系数为0.2007，在1%水平上显著；支持端系数为0.0573，在1%水平上显著；赔偿端系数为0.2245，在5%水平上显著。这说明2019年修法提供法定强度基础后，2021年司法解释进一步降低了规则不确定性，使诉讼请求和裁判适用更容易被激发。

![图3 2021年司法解释强化节点检验](../../../output/figures/academic_report/fig3_2021_judicial_interpretation_node.png)

图3 2021年司法解释强化节点检验。注：点为节点检验系数，横线为95%置信区间。

## 七、识别假设检验

表4报告三项时间识别检验。第一，平行趋势检验只使用政策前窗口，即2018年和2019年政策前样本，将2018年作为基期、2019年政策前作为比较期，检验正式施行前高暴露组是否已经相对于低暴露组发生差异化变化。结果显示，请求端、支持端和赔偿端均不显著。这不能证明两组在所有潜在维度上完全相同，但至少说明本文主要结果并非明显由正式施行前已经存在的差异化变化驱动。

第二，无预期效应检验将2019年5月至10月作为修法通过后、正式施行前的预期窗口。结果显示三端均不显著，说明没有证据表明原告或法院在正式施行前已经显著提前调整。第三，2021年司法解释节点检验显示三端均显著为正，表明司法解释不是推翻2019年主节点，而是体现后续规则细化带来的进一步释放。

{table4}

注：括号内为HC1稳健标准误。*、**、***分别表示p<0.10、p<0.05、p<0.01。赔偿端因变量为`log(1+判赔总额)`。

对照组污染压力测试进一步说明估计解释的边界。同原告污染检验显示，低暴露案件若与政策后高暴露案件共享同一原告，请求端和赔偿端会出现显著变化；剔除这类低暴露案件后，请求端和赔偿端系数反而更强。这说明同原告诉讼策略扩散并没有制造主结果，更可能使原始估计偏保守。同省同年污染检验显示，请求端对地方制度信号扩散更敏感；剔除高同省同年暴露的低暴露案件后，请求端不再显著，但赔偿端仍显著。这意味着请求端结果应解释为制度信号在诉讼生态中的扩散性影响，而不是完全封闭的个案净效应。

## 八、稳健性检验与机制解释

表5报告主要稳健性检验。时间口径方面，窄窗口2018—2021下请求端不显著，说明诉讼意愿变化并非修法后立即完成；排除2019年、将2019年全部视为政策前或全部视为政策后，请求端多数为正且显著，说明结果不完全依赖2019年内部切分。支持端在多数时间口径下仍不显著。赔偿端在各时间口径下均显著为正。

处理组定义方面，将模糊组并入低暴露时请求端显著，将模糊组并入高暴露时请求端不显著，说明边界案件会稀释高低暴露差异；仅H1或仅H2+H3定义高暴露时，请求端仍为正且边际显著。支持端只在H2+H3定义下显著，说明法院明确适用惩罚性赔偿更依赖重复侵权、处罚记录、通知后继续侵权等强事实基础。赔偿端在各处理组定义下均显著为正。

样本构成和地区结构方面，排除高频原告后，请求端和赔偿端仍显著为正，说明结果不是由少数批量维权主体单独驱动。加入省份固定效应后，请求端方向仍为正但不显著，说明地区平均差异会吸收部分请求端差异；赔偿端仍显著为正，说明金额强度结果在控制地区平均差异后仍然存在。

{table5}

注：括号内为HC1稳健标准误。*、**、***分别表示p<0.10、p<0.05、p<0.01。赔偿端因变量为`log(1+判赔总额)`。

机制上，门槛变量显示，惩罚性赔偿请求未被支持时，证明困难、计算基数不足以及法定赔偿吸收仍然是重要原因。主规格下，条件支持率的DID系数为0.0598，在10%水平上边际显著，但证明困难门槛、无法计算基数、法院转向法定赔偿等指标未呈现稳定下降。由此可见，修法提高的是可适用的赔偿强度空间，而不是自动放宽法院适用惩罚性赔偿的证明标准。法院可以通过提高总体判赔额回应严重侵权，但并不必然同步提高明确适用惩罚性赔偿标签的概率。

## 九、讨论与研究局限

本文结果显示，惩罚性赔偿制度的实践实现具有链条性。2019年修法提高法定强度后，请求端出现一定扩张，但这一扩张并不在所有规格下强显著；2021年司法解释进一步细化适用规则后，请求端和支持端变化更为明显；赔偿端则在基准回归、动态模型和稳健性检验中表现最稳定。这一结果与商标侵权裁判实践相符：法院面对严重侵权案件时，可以在赔偿数额中体现更强威慑，但仍会谨慎审查惩罚性赔偿的明确适用条件。

本文也存在限制。第一，高低暴露组并非随机分配，差异暴露DID依赖于高暴露定义的合理性。第二，政策前窗口较短，平行趋势检验只能在2018年与2019年政策前之间进行，无法提供更长时期的趋势证据。第三，公开裁判文书可能存在选择性公开和检索偏差，因此本文结论更适合解释公开一审裁判样本中的实践变化。第四，文本结构化抽取虽然经过清洗，但金额、倍数和门槛变量仍可能受到裁判文书表达差异影响。第五，对照组污染压力测试显示请求端存在扩散效应，因此请求端系数不宜解释为严格封闭条件下的个体处理效应。

这些限制要求本文保持克制的因果表述。更稳妥的结论是：在公开裁判样本中，2019年商标法修法与高暴露案件相对于低暴露案件的赔偿强度提升之间存在稳定关联；请求端存在扩张迹象但显著性有边界；支持端没有稳定同步扩张。

## 十、结论

本文考察2019年商标法惩罚性赔偿强化如何进入司法实践。研究表明，法定赔偿强度的提高并没有直接、强烈且稳定地刺激法院更频繁明确适用惩罚性赔偿；请求端虽有扩张迹象，但在短窗口和地区固定效应等规格下显著性下降。2021年司法解释细化适用规则后，请求端和支持端变化更清楚，说明制度文本强化需要通过后续规则明确才能更充分地进入诉讼和裁判实践。

与请求端和支持端相比，赔偿端结果最为稳定。判赔总额对数和判赔/请求比例均显著为正，动态模型中政策后多个年份的赔偿强度系数持续为正并达到常规显著性水平。这说明2019年修法提高惩罚性赔偿法定强度的立法目的，在金额端得到了较好体现。与此同时，法院适用惩罚性赔偿的司法门槛并未因立法强化而明显放宽，举证难度、计算基础和法定赔偿吸收仍是制度落地的关键约束。

因此，本文对惩罚性赔偿制度实效的概括是：2019年修法强化了赔偿强度空间，2021年司法解释进一步推动诉讼意愿和裁判适用，赔偿端最稳定地体现制度目标，而支持端仍受较高司法门槛约束。惩罚性赔偿制度并非没有进入司法实践，但它的实现方式不是支持率同步大幅提高，而是诉讼请求有限扩张、金额强度稳定释放与适用门槛持续并存。

## 附录：补充回归表

{table_a1}

注：括号内为HC1稳健标准误。*、**、***分别表示p<0.10、p<0.05、p<0.01。第4—6项样本量较小，解释时应保持谨慎。

{table_a2}

注：括号内为HC1稳健标准误。*、**、***分别表示p<0.10、p<0.05、p<0.01。

{table_a3}

注：括号内为HC1稳健标准误。门槛机制样本限于已提出惩罚性赔偿请求的案件。

## 参考文献

### （一）学术文献

[1] BERTRAND M, DUFLO E, MULLAINATHAN S. How much should we trust differences-in-differences estimates?[J]. The Quarterly Journal of Economics, 2004, 119(1): 249-275. DOI: 10.1162/003355304772839588.

[2] CALLAWAY B, SANT'ANNA P H C. Difference-in-differences with multiple time periods[J]. Journal of Econometrics, 2021, 225(2): 200-230. DOI: 10.1016/j.jeconom.2020.12.001.

[3] ROTH J, SANT'ANNA P H C, BILINSKI A, et al. What's trending in difference-in-differences? A synthesis of the recent econometrics literature[J]. Journal of Econometrics, 2023, 235(2): 2218-2244.

[4] ARONOW P M, SAMII C. Estimating average causal effects under general interference, with application to a social network experiment[J]. The Annals of Applied Statistics, 2017, 11(4): 1912-1947. DOI: 10.1214/16-AOAS1005.

[5] CLARKE D. Estimating difference-in-differences in the presence of spillovers[R]. MPRA Paper No. 81604, 2017.

[6] BUTTS K. Difference-in-differences estimation with spatial spillovers[R]. arXiv:2105.03737, 2021.

[7] WAGNER A K, SOUMERAI S B, ZHANG F, et al. Segmented regression analysis of interrupted time series studies in medication use research[J]. Journal of Clinical Pharmacy and Therapeutics, 2002, 27(4): 299-309. DOI: 10.1046/j.1365-2710.2002.00430.x.

[8] LOPEZ BERNAL J, CUMMINS S, GASPARRINI A. Interrupted time series regression for the evaluation of public health interventions: a tutorial[J]. International Journal of Epidemiology, 2017, 46(1): 348-355. DOI: 10.1093/ije/dyw098.

### （二）规范性文件与司法文件

[9] 全国人民代表大会常务委员会. 中华人民共和国商标法（2019年修正）[Z/OL]. 2019. https://flk.npc.gov.cn/.

[10] 最高人民法院. 最高人民法院关于审理侵害知识产权民事案件适用惩罚性赔偿的解释：法释〔2021〕4号[Z/OL]. 2021. https://www.court.gov.cn/fabu/xiangqing/288861.html.

[11] 最高人民法院. 《最高人民法院关于审理侵害知识产权民事案件适用惩罚性赔偿的解释》的理解与适用[EB/OL]. 2021. https://www.court.gov.cn/zixun/xiangqing/297121.html.
"""
    REPORT_PATH.write_text(text, encoding="utf-8", newline="\n")


def main():
    make_figures()
    build_report()


if __name__ == "__main__":
    main()
