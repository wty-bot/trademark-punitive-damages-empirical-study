# -*- coding: utf-8 -*-
"""Stage 2: extract structured JSON from judgment DOCX files with an LLM."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json_repair
from docx import Document
from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


API_KEY = os.environ.get("STAGE2_API_KEY", "")
BASE_URL = os.environ.get("STAGE2_BASE_URL", "https://token-plan-sgp.xiaomimimo.com/v1")
MODEL_NAME = os.environ.get("STAGE2_MODEL", "mimo-v2.5")
MAX_WORKERS = int(os.environ.get("STAGE2_MAX_WORKERS", "8"))

API_TIMEOUT = int(os.environ.get("STAGE2_API_TIMEOUT", "180"))
MAX_TOKENS = int(os.environ.get("STAGE2_MAX_TOKENS", "32768"))
RETRY_ATTEMPTS = 3
RETRY_MIN_WAIT = 5
RETRY_MAX_WAIT = 45
RETRY_MULTIPLIER = 2

client: OpenAI | None = None
log_file_handle = None
print_lock = threading.RLock()
save_lock = threading.Lock()


@dataclass(frozen=True)
class Stage2Task:
    folder_id: str
    docx_path: Path

    @property
    def filename(self) -> str:
        return self.docx_path.name


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def setup_logging(log_file: Path | None = None, append: bool = False) -> None:
    global log_file_handle
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file_handle = log_file.open("a" if append else "w", encoding="utf-8", buffering=1)
        log(f"Log file: {log_file}")


def close_logging() -> None:
    global log_file_handle
    if log_file_handle:
        log_file_handle.close()
        log_file_handle = None


def log(message: str = "") -> None:
    with print_lock:
        print(message, flush=True)
        if log_file_handle:
            log_file_handle.write(f"{message}\n")
            log_file_handle.flush()


def discover_docx_folders(source_root: Path, requested_folders: list[str] | None = None) -> list[tuple[str, Path]]:
    if requested_folders:
        candidates = [(folder_id, source_root / f"{folder_id}_docx") for folder_id in requested_folders]
    else:
        candidates = [
            (match.group(1), path)
            for path in source_root.iterdir()
            if path.is_dir() and (match := re.fullmatch(r"(\d+)_docx", path.name))
        ]

    candidates.sort(key=lambda item: natural_key(item[0]))
    return [
        (folder_id, folder_path)
        for folder_id, folder_path in candidates
        if folder_path.exists() and collect_docx_files(folder_path)
    ]


def collect_docx_files(folder_path: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in folder_path.iterdir()
            if path.is_file() and path.suffix.lower() == ".docx" and not path.name.startswith("~$")
        ],
        key=lambda path: natural_key(path.name),
    )


def read_docx_text(docx_path: Path) -> str | None:
    try:
        document = Document(docx_path)
        parts: list[str] = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                parts.append(text)
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    except Exception:
        return None


def clean_json_response(raw_response: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_response, flags=re.DOTALL)
    cleaned = re.sub(r"```json\s*", "", cleaned)
    cleaned = re.sub(r"```", "", cleaned)
    if cleaned.startswith("\ufeff"):
        cleaned = cleaned[1:]
    return cleaned.strip()


def build_system_prompt() -> str:
    return """
你是一个面向法学实证研究的裁判文书结构化抽取助手。

请阅读商标侵权纠纷一审民事判决书全文，抽取与商标法惩罚性赔偿研究有关的信息。要求：

1. 只根据文书原文抽取，不要编造。
2. 能摘录原文的字段尽量保留关键原文表述，不要改写成泛泛总结。
3. 金额统一保留原文数值和单位；无法判断时填空字符串或 null。
4. 布尔字段无法判断时填 null，不要强行填 true 或 false。
5. 必须返回纯 JSON 对象，不要输出解释、Markdown 或代码块。

请返回以下 JSON 结构：

{
  "is_target_trademark_infringement_case": boolean|null,
  "non_target_reason": string,
  "case_number": string,
  "court_name": string,
  "judgment_date": string,
  "case_cause": string,
  "procedure": string,
  "plaintiffs": [string],
  "defendants": [string],
  "third_parties": [string],
  "plaintiff_claims_text": string,
  "defendant_arguments_text": string,
  "court_found_facts_text": string,
  "court_reasoning_text": string,
  "judgment_result_text": string,
  "trademark_names_or_numbers": [string],
  "alleged_infringing_goods_or_services": string,
  "infringement_type": string,
  "is_punitive_damages_claimed": boolean|null,
  "punitive_damages_claim_text": string,
  "claimed_punitive_damages_amount": string,
  "is_punitive_damages_supported": boolean|null,
  "supported_punitive_damages_amount": string,
  "punitive_damages_multiplier": string,
  "compensatory_damages_amount": string,
  "reasonable_expenses_amount": string,
  "total_awarded_amount": string,
  "malice_finding_text": string,
  "serious_circumstances_finding_text": string,
  "calculation_basis_text": string,
  "legal_basis_text": string,
  "key_original_paragraphs": [string],
  "notes": string
}
"""


def build_user_prompt(text_content: str) -> str:
    return f"【判决书全文】\n{text_content}"


@retry(
    stop=stop_after_attempt(RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_MULTIPLIER, min=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT),
    retry=retry_if_exception_type(Exception),
)
def request_completion(system_prompt: str, user_prompt: str) -> str:
    global client
    if client is None:
        if not API_KEY:
            raise RuntimeError("STAGE2_API_KEY is not set")
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=API_TIMEOUT)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=MAX_TOKENS,
    )
    choice = response.choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise RuntimeError("LLM response truncated by max_tokens")
    return choice.message.content or ""


def process_docx(task: Stage2Task) -> dict[str, Any]:
    text_content = read_docx_text(task.docx_path)
    if not text_content:
        return {
            "folder_id": task.folder_id,
            "filename": task.filename,
            "full_path": str(task.docx_path),
            "status": "read_error",
            "error_msg": "DOCX text could not be read",
            "data": None,
        }

    try:
        raw_response = request_completion(build_system_prompt(), build_user_prompt(text_content))
        json_text = clean_json_response(raw_response)
        data = json_repair.loads(json_text)
        if not isinstance(data, dict):
            raise ValueError(f"LLM returned {type(data).__name__}, expected object")

        data["origin_filename"] = task.filename
        data["source_folder_id"] = task.folder_id
        data["source_docx_path"] = str(task.docx_path)
        return {
            "folder_id": task.folder_id,
            "filename": task.filename,
            "full_path": str(task.docx_path),
            "status": "success",
            "data": data,
        }
    except Exception as exc:
        return {
            "folder_id": task.folder_id,
            "filename": task.filename,
            "full_path": str(task.docx_path),
            "status": "api_error",
            "error_msg": str(exc),
            "data": None,
        }


def copy_problem_docx(src_path: Path, folder_id: str, target_root: Path) -> Path | str:
    try:
        target_dir = target_root / f"{folder_id}_docx"
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / src_path.name
        shutil.copy2(src_path, target_path)
        return target_path
    except Exception as exc:
        return f"copy_failed: {exc}"


def save_folder_json_if_complete(
    folder_id: str,
    tracker: dict[str, dict[str, Any]],
    output_json_root: Path,
) -> None:
    info = tracker[folder_id]
    if info["finished"] != info["total"]:
        return

    results = info["results"]
    failures = info["failures"]
    current_time = time.strftime("%H:%M:%S")

    if results:
        results.sort(key=lambda item: item.get("origin_filename", ""))
        output_path = output_json_root / f"{folder_id}.json"
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"[{current_time}] Folder {folder_id} archived: {len(results)} successful records")

    if failures:
        failure_path = output_json_root / "_FAILED_RECORDS" / f"{folder_id}.json"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        failure_path.write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"[{current_time}] Folder {folder_id} failures archived: {len(failures)} records")


def checkpoint_record_path(output_json_root: Path, task: Stage2Task) -> Path:
    return output_json_root / "_CHECKPOINT_RECORDS" / task.folder_id / f"{task.docx_path.stem}.json"


def checkpoint_failure_path(output_json_root: Path, task: Stage2Task) -> Path:
    return output_json_root / "_CHECKPOINT_FAILURES" / task.folder_id / f"{task.docx_path.stem}.json"


def write_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size <= 20:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def format_progress(completed: int, total: int, success_count: int, failed_count: int) -> str:
    if total <= 0:
        return "[------------------------] 0/0   0.0%"
    width = 24
    ratio = completed / total
    done = min(width, int(ratio * width))
    bar = "#" * done + "-" * (width - done)
    return f"[{bar}] {completed}/{total} {ratio * 100:5.1f}% | success {success_count} | failed {failed_count}"


def build_tasks(source_root: Path, requested_folders: list[str] | None = None) -> list[Stage2Task]:
    tasks: list[Stage2Task] = []
    for folder_id, folder_path in discover_docx_folders(source_root, requested_folders):
        for docx_path in collect_docx_files(folder_path):
            tasks.append(Stage2Task(folder_id=folder_id, docx_path=docx_path))
    return tasks


def filter_completed_tasks(tasks: list[Stage2Task], output_json_root: Path) -> list[Stage2Task]:
    completed_folders = {
        path.stem
        for path in output_json_root.glob("*.json")
        if path.is_file() and path.stat().st_size > 100
    }
    return [
        task
        for task in tasks
        if task.folder_id not in completed_folders
        and load_checkpoint(checkpoint_record_path(output_json_root, task)) is None
    ]


def initialize_tracker(
    all_tasks: list[Stage2Task],
    pending_tasks: list[Stage2Task],
    output_json_root: Path,
) -> dict[str, dict[str, Any]]:
    pending_keys = {(task.folder_id, task.filename) for task in pending_tasks}
    tracker: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "finished": 0, "results": [], "failures": []})

    completed_folders = {
        path.stem
        for path in output_json_root.glob("*.json")
        if path.is_file() and path.stat().st_size > 100
    }
    for task in all_tasks:
        if task.folder_id in completed_folders:
            continue

        tracker[task.folder_id]["total"] += 1
        if (task.folder_id, task.filename) in pending_keys:
            continue

        checkpoint = load_checkpoint(checkpoint_record_path(output_json_root, task))
        if checkpoint is not None:
            tracker[task.folder_id]["finished"] += 1
            tracker[task.folder_id]["results"].append(checkpoint)

    return tracker


def run_stage2(
    source_root: Path,
    output_json_root: Path,
    requested_folders: list[str] | None = None,
    resume: bool = True,
) -> None:
    output_json_root.mkdir(parents=True, exist_ok=True)
    invalid_docx_root = output_json_root / "_NON_TARGET_FILES"
    failed_docx_root = output_json_root / "_FAILED_FILES"

    all_tasks = build_tasks(source_root, requested_folders)
    tasks = all_tasks
    if resume:
        tasks = filter_completed_tasks(tasks, output_json_root)

    if not tasks:
        log("No pending DOCX tasks found.")
        return

    tracker = initialize_tracker(all_tasks, tasks, output_json_root)

    log(f"Pending DOCX tasks: {len(tasks)}")
    log(f"Concurrent workers: {MAX_WORKERS}")

    completed_count = 0
    success_count = 0
    failed_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {executor.submit(process_docx, task): task for task in tasks}
        for future in concurrent.futures.as_completed(future_to_task):
            result = future.result()
            completed_count += 1
            folder_id = result["folder_id"]
            filename = result["filename"]
            docx_path = Path(result["full_path"])

            with save_lock:
                tracker[folder_id]["finished"] += 1
                current_time = time.strftime("%H:%M:%S")

                if result["status"] == "success":
                    data = result["data"]
                    success_count += 1
                    write_checkpoint(checkpoint_record_path(output_json_root, future_to_task[future]), data)
                    tracker[folder_id]["results"].append(data)
                    if data.get("is_target_trademark_infringement_case") is False:
                        copy_problem_docx(docx_path, folder_id, invalid_docx_root)
                    progress = format_progress(completed_count, len(tasks), success_count, failed_count)
                    log(f"[{current_time}] {progress} [Folder {folder_id}] {filename} -> success")
                else:
                    failed_count += 1
                    failure_record = {
                        "folder_id": folder_id,
                        "filename": filename,
                        "full_path": str(docx_path),
                        "status": result["status"],
                        "error_msg": result.get("error_msg", ""),
                    }
                    write_checkpoint(checkpoint_failure_path(output_json_root, future_to_task[future]), failure_record)
                    tracker[folder_id]["failures"].append(failure_record)
                    copy_problem_docx(docx_path, folder_id, failed_docx_root)
                    progress = format_progress(completed_count, len(tasks), success_count, failed_count)
                    log(f"[{current_time}] {progress} [Folder {folder_id}] {filename} -> failed: {result.get('error_msg')}")

                save_folder_json_if_complete(folder_id, tracker, output_json_root)

    log(f"Stage 2 complete: success {success_count} | failed {failed_count}")
