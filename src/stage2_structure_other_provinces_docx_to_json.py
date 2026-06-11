# -*- coding: utf-8 -*-
"""Stage 2 clean structure extraction for other-province DOCX batches."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json_repair
from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.stage2_extract_docx_to_json import clean_json_response, read_docx_text


API_KEY = os.environ.get("STAGE2_OTHER_API_KEY", "")
BASE_URL = os.environ.get("STAGE2_OTHER_BASE_URL", "https://web-ai-media-editor.cn/v1")
MODEL_NAME = os.environ.get("STAGE2_OTHER_MODEL", "deepseek-v4-flash")
MAX_WORKERS = int(os.environ.get("STAGE2_OTHER_MAX_WORKERS", "8"))
API_TIMEOUT = int(os.environ.get("STAGE2_OTHER_API_TIMEOUT", "360"))
MAX_TOKENS = int(os.environ.get("STAGE2_OTHER_MAX_TOKENS", "32768"))
RETRY_ATTEMPTS = 3
RETRY_MIN_WAIT = 5
RETRY_MAX_WAIT = 60
RETRY_MULTIPLIER = 2

client: OpenAI | None = None
print_lock = threading.RLock()
save_lock = threading.Lock()
log_file_handle = None


@dataclass(frozen=True)
class Stage2StructureTask:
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
        pairs = [(folder_id, source_root / f"{folder_id}_docx") for folder_id in requested_folders]
    else:
        pairs = []
        for path in source_root.iterdir():
            if path.is_dir():
                match = re.fullmatch(r"(\d+)_docx", path.name)
                if match:
                    pairs.append((match.group(1), path))
    return sorted(
        [(folder_id, path) for folder_id, path in pairs if path.exists()],
        key=lambda item: natural_key(item[0]),
    )


def collect_docx_files(folder_path: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in folder_path.iterdir()
            if path.is_file() and path.suffix.lower() == ".docx" and not path.name.startswith("~$")
        ],
        key=lambda path: natural_key(path.name),
    )


def build_tasks(source_root: Path, requested_folders: list[str] | None = None) -> list[Stage2StructureTask]:
    tasks: list[Stage2StructureTask] = []
    for folder_id, folder_path in discover_docx_folders(source_root, requested_folders):
        for docx_path in collect_docx_files(folder_path):
            tasks.append(Stage2StructureTask(folder_id=folder_id, docx_path=docx_path))
    return tasks


def output_record_path(output_root: Path, task: Stage2StructureTask) -> Path:
    return output_root / "_CHECKPOINT_RECORDS" / task.folder_id / f"{task.docx_path.stem}.json"


def output_failure_path(output_root: Path, task: Stage2StructureTask) -> Path:
    return output_root / "_CHECKPOINT_FAILURES" / task.folder_id / f"{task.docx_path.stem}.json"


def output_diagnostic_path(output_root: Path, task: Stage2StructureTask) -> Path:
    return output_root / "_DIAGNOSTICS_RAW_RESPONSES" / task.folder_id / f"{task.docx_path.stem}.txt"


def load_json_object(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size <= 20:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def completed_folder_ids(output_root: Path) -> set[str]:
    return {
        path.stem
        for path in output_root.glob("*.json")
        if path.is_file() and path.stem.isdigit() and path.stat().st_size > 100
    }


def filter_pending_tasks(tasks: list[Stage2StructureTask], output_root: Path) -> list[Stage2StructureTask]:
    completed = completed_folder_ids(output_root)
    return [
        task
        for task in tasks
        if task.folder_id not in completed
        and load_json_object(output_record_path(output_root, task)) is None
    ]


def structure_prompt() -> str:
    return """
你是法律裁判文书结构化助手。请把一份民事判决书切分为结构化原文 JSON。

严格要求：
1. 只做原文结构切分，不提取研究变量，不判断惩罚性赔偿是否主张或支持。
2. 不要保留全文备用字段，不要输出 full_text。
3. 各段落字段应尽量保留原文表达；如果文书没有对应部分，填空字符串或空数组。
4. 只返回纯 JSON 对象，不要 Markdown、解释或代码块。

字段如下：
{
  "case_title": "案名，可从文件名或文首标题归纳；不要加入无关后缀",
  "case_number": "案号",
  "court_name": "审理法院",
  "judgment_date": "裁判日期",
  "case_cause": "案由",
  "procedure": "审理程序，如一审",
  "plaintiffs": ["原告姓名或名称"],
  "defendants": ["被告姓名或名称"],
  "third_parties": ["第三人姓名或名称"],
  "plaintiff_claims": "原告诉讼请求及事实理由；通常从原告诉称、原告向本院提出诉讼请求等部分提取",
  "defendant_arguments": "被告辩称、答辩意见；缺席或未答辩应按原文情况记录",
  "court_found_facts": "法院查明、经审理查明、本院查明等事实认定部分",
  "court_reasoning": "本院认为、裁判理由部分",
  "judgment_result": "判决如下、裁判结果、判决主文部分",
  "litigation_fee": "案件受理费、诉讼费负担部分，如能稳定定位则提取"
}
"""


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=RETRY_MULTIPLIER, min=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT),
    stop=stop_after_attempt(RETRY_ATTEMPTS),
    reraise=True,
)
def request_completion(system_prompt: str, user_prompt: str) -> str:
    global client
    if client is None:
        if not API_KEY:
            raise RuntimeError("STAGE2_OTHER_API_KEY is not set")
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


def parse_json_object_response(response: str) -> dict[str, Any]:
    data = json_repair.loads(clean_json_response(response))
    if isinstance(data, str):
        data = json_repair.loads(clean_json_response(data))
    if isinstance(data, str):
        stripped = data.strip()
        start_positions = [pos for pos in [stripped.find("{"), stripped.find("[")] if pos >= 0]
        if start_positions:
            candidate = stripped[min(start_positions):]
            data = json_repair.loads(clean_json_response(candidate))
    if not isinstance(data, dict):
        raise ValueError(f"LLM returned {type(data).__name__}, expected object")
    return data


def process_task(task: Stage2StructureTask, output_root: Path | None = None) -> dict[str, Any]:
    text = read_docx_text(task.docx_path)
    if not text:
        return {
            "folder_id": task.folder_id,
            "filename": task.filename,
            "status": "read_error",
            "error_msg": "DOCX text could not be read",
            "data": None,
        }
    try:
        response = request_completion(structure_prompt(), f"【判决书全文】\n{text}")
        try:
            data = parse_json_object_response(response)
        except Exception:
            if output_root is not None:
                raw_path = output_diagnostic_path(output_root, task)
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(response, encoding="utf-8")
            raise
        data["source_folder_id"] = task.folder_id
        data["origin_filename"] = task.filename
        data["source_docx_path"] = str(task.docx_path)
        return {
            "folder_id": task.folder_id,
            "filename": task.filename,
            "status": "success",
            "data": data,
        }
    except Exception as exc:
        return {
            "folder_id": task.folder_id,
            "filename": task.filename,
            "status": "api_error",
            "error_msg": str(exc),
            "data": None,
        }


def initialize_tracker(
    all_tasks: list[Stage2StructureTask],
    pending_tasks: list[Stage2StructureTask],
    output_root: Path,
) -> dict[str, dict[str, Any]]:
    pending_keys = {(task.folder_id, task.filename) for task in pending_tasks}
    completed = completed_folder_ids(output_root)
    tracker: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "finished": 0, "results": [], "failures": []})
    for task in all_tasks:
        if task.folder_id in completed:
            continue
        tracker[task.folder_id]["total"] += 1
        if (task.folder_id, task.filename) in pending_keys:
            continue
        existing = load_json_object(output_record_path(output_root, task))
        if existing is not None:
            tracker[task.folder_id]["finished"] += 1
            tracker[task.folder_id]["results"].append(existing)
    return tracker


def save_folder_if_complete(folder_id: str, tracker: dict[str, dict[str, Any]], output_root: Path) -> None:
    info = tracker[folder_id]
    if info["finished"] != info["total"]:
        return
    results = sorted(info["results"], key=lambda item: item.get("origin_filename", ""))
    write_json(output_root / f"{folder_id}.json", results)
    if info["failures"]:
        write_json(output_root / "_FAILED_RECORDS" / f"{folder_id}.json", info["failures"])
    log(f"Folder {folder_id} archived: success {len(results)} | failed {len(info['failures'])}")


def format_progress(done: int, total: int, success: int, failed: int) -> str:
    if total <= 0:
        return "[------------------------] 0/0   0.0%"
    width = 24
    ratio = done / total
    bar_done = min(width, int(ratio * width))
    bar = "#" * bar_done + "-" * (width - bar_done)
    return f"[{bar}] {done}/{total} {ratio * 100:5.1f}% | success {success} | failed {failed}"


def run_stage2_structure(
    source_root: Path,
    output_root: Path,
    requested_folders: list[str] | None = None,
    resume: bool = True,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    all_tasks = build_tasks(source_root, requested_folders)
    pending_tasks = filter_pending_tasks(all_tasks, output_root) if resume else all_tasks
    if not pending_tasks:
        log("No pending DOCX tasks found.")
        return
    tracker = initialize_tracker(all_tasks, pending_tasks, output_root)
    log(f"Pending DOCX tasks: {len(pending_tasks)}")
    log(f"Concurrent workers: {MAX_WORKERS}")
    log(f"Model: {MODEL_NAME}")

    completed_count = 0
    success_count = 0
    failed_count = 0
    total = len(pending_tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {executor.submit(process_task, task, output_root): task for task in pending_tasks}
        for future in concurrent.futures.as_completed(future_to_task):
            task = future_to_task[future]
            result = future.result()
            completed_count += 1
            with save_lock:
                tracker[task.folder_id]["finished"] += 1
                if result["status"] == "success":
                    success_count += 1
                    data = result["data"]
                    tracker[task.folder_id]["results"].append(data)
                    write_json(output_record_path(output_root, task), data)
                    failure_path = output_failure_path(output_root, task)
                    if failure_path.exists():
                        failure_path.unlink()
                    status_text = "success"
                else:
                    failed_count += 1
                    failure = {
                        "folder_id": task.folder_id,
                        "filename": task.filename,
                        "status": result["status"],
                        "error_msg": result.get("error_msg", ""),
                    }
                    tracker[task.folder_id]["failures"].append(failure)
                    write_json(output_failure_path(output_root, task), failure)
                    status_text = f"failed: {failure['error_msg']}"
                progress = format_progress(completed_count, total, success_count, failed_count)
                log(f"[{time.strftime('%H:%M:%S')}] {progress} [Folder {task.folder_id}] {task.filename} -> {status_text}")
                save_folder_if_complete(task.folder_id, tracker, output_root)

    log(f"Stage 2 other-provinces structure complete: success {success_count} | failed {failed_count}")
