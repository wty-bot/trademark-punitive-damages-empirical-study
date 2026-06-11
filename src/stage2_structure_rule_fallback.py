# -*- coding: utf-8 -*-
"""Rule-based fallback for clean Stage 2 judgment structure extraction."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.stage2_extract_docx_to_json import read_docx_text


def nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]


def compact_text(text: str) -> str:
    return re.sub(r"\s+", "\n", text).strip()


def first_match(patterns: list[str], text: str, flags: int = 0) -> str:
    for pattern in patterns:
        match = re.search(pattern, text, flags)
        if match:
            return match.group(1).strip()
    return ""


def find_index(text: str, patterns: list[str], start: int = 0) -> int:
    positions = []
    for pattern in patterns:
        match = re.search(pattern, text[start:])
        if match:
            positions.append(start + match.start())
    return min(positions) if positions else -1


def section_between(text: str, starts: list[str], ends: list[str], search_start: int = 0) -> str:
    start = find_index(text, starts, search_start)
    if start < 0:
        return ""
    end = find_index(text, ends, start + 1)
    if end < 0:
        end = len(text)
    return compact_text(text[start:end])


def names_after_label(text: str, label: str) -> list[str]:
    names: list[str] = []
    if label == "原告":
        search_text = text[:5000]
        patterns = [
            r"原告[:：]?(.{1,80}?)(?:向本院提出诉讼请求|诉称|与被告|因与)",
            r"原告[:：]?([^。\n；;，,]{2,80})",
        ]
    elif label == "被告":
        search_text = text
        patterns = [
            r"被告[:：]?(.{1,80}?)(?:辩称|答辩称|未作答辩|未到庭)",
            r"被告[:：]?([^。\n；;，,]{2,80})",
        ]
    else:
        search_text = text[:5000]
        patterns = [rf"{label}[:：]?([^。\n；;，,]{{2,80}})"]
    for pattern in patterns:
        for match in re.finditer(pattern, search_text):
            raw = match.group(1)
            parts = re.split(r"[、,，；;]\s*", raw)
            for part in parts:
                name = re.sub(r"(向本院|委托诉讼代理人|法定代表人|住所地|统一社会信用代码|诉称|辩称).*$", "", part).strip()
                name = name.strip("：:，,；;。 ")
                if 1 < len(name) <= 80 and name not in names:
                    names.append(name)
        if names:
            break
    return names


def infer_case_cause(title: str, text: str) -> str:
    cause = first_match([r"案由[:：]\s*([^\n。]+)"], text[:3000])
    if cause:
        return cause
    match = re.search(r"([\u4e00-\u9fa5、，,（）()A-Za-z0-9]+纠纷)", title)
    return match.group(1).strip() if match else ""


def infer_procedure(title: str, text: str) -> str:
    if "再审" in title or "再审" in text[:2000]:
        return "再审"
    if "二审" in title or "上诉" in text[:2000]:
        return "二审"
    if "一审" in title or "一审" in text[:2000]:
        return "一审"
    return ""


def extract_litigation_fee(text: str) -> str:
    result_start = find_index(text, [r"判决如下", r"裁定如下"])
    fee_source = text[result_start:] if result_start >= 0 else text[-3000:]
    matches = re.findall(r"[^。\n]*(?:案件受理费|受理费|诉讼费|公告费|保全费)[^。\n。]*[。]?", fee_source)
    matches = [item for item in matches if re.search(r"(负担|承担|减半|收取|计|元)", item)]
    if not matches:
        return ""
    return compact_text("\n".join(matches[-3:]))


def extract_judgment_date(lines: list[str], text: str) -> str:
    date_patterns = [
        r"([二〇零一二三四五六七八九十○Ｏ0-9]{4}年[一二三四五六七八九十0-9]{1,3}月[一二三四五六七八九十0-9]{1,3}日)",
        r"(\d{4}年\d{1,2}月\d{1,2}日)",
    ]
    tail = "\n".join(lines[-60:])
    matches: list[str] = []
    for pattern in date_patterns:
        matches.extend(re.findall(pattern, tail))
    if matches:
        return matches[-1].strip()
    return ""


def extract_rule_based_record(docx_path: Path, folder_id: str, filename: str) -> dict[str, Any]:
    text = read_docx_text(docx_path)
    lines = nonempty_lines(text)
    joined = "\n".join(lines)
    title = lines[0] if lines else docx_path.stem
    if len(lines) > 1 and lines[1] == title:
        title = lines[0]

    case_number_candidates = re.findall(r"((?:（|\()\d{4}(?:）|\))[^，。\n；;]{0,50}号)", joined[:5000])
    case_number = next((item.strip() for item in case_number_candidates if re.search(r"(民初|民终|民申|民再|知民|知民初|知民终|民辖终)", item)), "")
    court_name = first_match([r"^([\u4e00-\u9fa5]{2,40}(?:人民法院|知识产权法院|互联网法院))$"], "\n".join(lines[:20]), re.MULTILINE)
    if not court_name:
        court_name = first_match([r"审理法院\s*[:：]\s*([^\n]+)", r"审理法院\s*\n[:：]\s*\n([^\n]+)"], joined[:1000])
    if not case_number:
        case_number = first_match([r"案号\s*[:：]\s*([^\n]+号)", r"案号\s*\n[:：]\s*\n([^\n]+号)"], joined[:1000])
    summary_date = first_match([r"裁判日期\s*[:：]\s*([0-9.年月日*＊****]+)", r"裁判日期\s*\n[:：]\s*\n([0-9.年月日*＊****]+)"], joined[:1000])
    summary_cause = first_match([r"案由\s*[:：]\s*([^\n]+)", r"案由\s*\n[:：]\s*\n([^\n]+)"], joined[:1000])

    plaintiff_claims = section_between(
        joined,
        [r"原告[^。\n]{0,80}(?:提出诉讼请求|诉称|向本院提出诉讼请求)", r"原告诉称", r"原告向本院提出诉讼请求"],
        [r"被告[^。\n]{0,80}(?:辩称|答辩称|未作答辩|未到庭)", r"经审理查明", r"本院查明", r"本院认定事实"],
    )
    defendant_arguments = section_between(
        joined,
        [r"被告[^。\n]{0,80}(?:辩称|答辩称|未作答辩|未到庭)", r"被告辩称"],
        [r"经审理查明", r"本院查明", r"本院认定事实", r"经审理认定事实", r"本院认为"],
    )
    court_found_facts = section_between(
        joined,
        [r"经审理查明", r"本院查明", r"本院认定事实", r"经审理认定事实"],
        [r"本院认为"],
    )
    court_reasoning = section_between(
        joined,
        [r"本院认为"],
        [r"判决如下", r"裁定如下", r"综上", r"依照"],
    )
    if "本院认为" in joined and not court_reasoning:
        court_reasoning = section_between(joined, [r"本院认为"], [r"判决如下", r"裁定如下"])
    judgment_result = section_between(
        joined,
        [r"判决如下", r"裁定如下"],
        [r"如不服本判决", r"如不服本裁定", r"审判长", r"审判员", r"人民陪审员", r"二〇", r"\d{4}年"],
    )

    return {
        "case_title": title,
        "case_number": case_number,
        "court_name": court_name,
        "judgment_date": summary_date or extract_judgment_date(lines, joined),
        "case_cause": summary_cause or infer_case_cause(title, joined),
        "procedure": infer_procedure(title, joined),
        "plaintiffs": names_after_label(joined, "原告"),
        "defendants": names_after_label(joined, "被告"),
        "third_parties": names_after_label(joined, "第三人"),
        "plaintiff_claims": plaintiff_claims,
        "defendant_arguments": defendant_arguments,
        "court_found_facts": court_found_facts,
        "court_reasoning": court_reasoning,
        "judgment_result": judgment_result,
        "litigation_fee": extract_litigation_fee(joined),
        "source_folder_id": folder_id,
        "origin_filename": filename,
        "source_docx_path": str(docx_path),
    }
