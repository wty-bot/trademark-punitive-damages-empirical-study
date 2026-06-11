# -*- coding: utf-8 -*-
"""Stage 3 variable extraction: structured Stage2 JSON -> research variables."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json_repair
from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


BASE_URL = os.environ.get("STAGE3_BASE_URL", "https://token-plan-sgp.xiaomimimo.com/v1")
MODEL_NAME = os.environ.get("STAGE3_MODEL", "mimo-v2.5")
API_KEY = os.environ.get("STAGE3_API_KEY", "")
MAX_WORKERS = int(os.environ.get("STAGE3_MAX_WORKERS", "8"))
API_TIMEOUT = int(os.environ.get("STAGE3_API_TIMEOUT", "180"))
MAX_TOKENS = int(os.environ.get("STAGE3_MAX_TOKENS", "32768"))
RETRY_ATTEMPTS = int(os.environ.get("STAGE3_RETRY_ATTEMPTS", "3"))
RETRY_MIN_WAIT = int(os.environ.get("STAGE3_RETRY_MIN_WAIT", "8"))
RETRY_MAX_WAIT = int(os.environ.get("STAGE3_RETRY_MAX_WAIT", "60"))
RETRY_MULTIPLIER = int(os.environ.get("STAGE3_RETRY_MULTIPLIER", "2"))

PROMPT_DEPENDENCIES: dict[str, list[str]] = {
    "p01_punitive_claim_request": [],
    "p02_punitive_court_outcome": ["p01_punitive_claim_request"],
    "p03_damage_amount_calculation": [],
    "p04_gatekeeping_evidence_burden": [
        "p01_punitive_claim_request",
        "p02_punitive_court_outcome",
        "p03_damage_amount_calculation",
    ],
}

print_lock = threading.RLock()
write_lock = threading.Lock()
log_file_handle = None
client: OpenAI | None = None


@dataclass(frozen=True)
class Stage3Task:
    corpus_name: str
    folder_id: str
    source_json_path: Path
    record_index: int
    record: dict[str, Any]

    @property
    def origin_filename(self) -> str:
        value = self.record.get("origin_filename")
        return str(value) if value else f"record_{self.record_index + 1}"

    @property
    def case_number(self) -> str:
        return str(self.record.get("case_number") or "")

    @property
    def record_key(self) -> str:
        raw = "|".join(
            [
                self.corpus_name,
                self.folder_id,
                str(self.record_index),
                self.origin_filename,
                self.case_number,
            ]
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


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


def clean_json_response(raw_response: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_response, flags=re.DOTALL)
    cleaned = re.sub(r"```json\s*", "", cleaned)
    cleaned = re.sub(r"```", "", cleaned)
    if cleaned.startswith("\ufeff"):
        cleaned = cleaned[1:]
    return cleaned.strip()


def parse_json_object_response(response: str) -> dict[str, Any]:
    data = json_repair.loads(clean_json_response(response))
    if isinstance(data, str):
        data = json_repair.loads(clean_json_response(data))
    if not isinstance(data, dict):
        raise ValueError(f"LLM returned {type(data).__name__}, expected object")
    return data


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json_object(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size <= 20:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def load_stage2_tasks(input_roots: list[Path]) -> list[Stage3Task]:
    tasks: list[Stage3Task] = []
    for input_root in input_roots:
        corpus_name = input_root.name
        if not input_root.exists():
            raise FileNotFoundError(f"Stage2 input root does not exist: {input_root}")
        source_files = sorted(
            [path for path in input_root.glob("*.json") if path.is_file() and path.stem.isdigit()],
            key=lambda path: natural_key(path.stem),
        )
        for source_json_path in source_files:
            data = json.loads(source_json_path.read_text(encoding="utf-8"))
            records = data if isinstance(data, list) else [data]
            for index, record in enumerate(records):
                if not isinstance(record, dict):
                    continue
                folder_id = str(record.get("source_folder_id") or source_json_path.stem)
                tasks.append(
                    Stage3Task(
                        corpus_name=corpus_name,
                        folder_id=folder_id,
                        source_json_path=source_json_path,
                        record_index=index,
                        record=record,
                    )
                )
    return tasks


def selected_tasks(tasks: list[Stage3Task], limit: int | None = None) -> list[Stage3Task]:
    return tasks[:limit] if limit and limit > 0 else tasks


def prompt_file_name(prompt_path: Path) -> str:
    return prompt_path.stem


def load_prompt(prompt_path: Path) -> tuple[str, str]:
    content = prompt_path.read_text(encoding="utf-8")
    if "===SYSTEM===" not in content or "===USER===" not in content:
        raise ValueError(f"Prompt must contain ===SYSTEM=== and ===USER===: {prompt_path}")
    _, rest = content.split("===SYSTEM===", 1)
    system, user = rest.split("===USER===", 1)
    return system.strip(), user.strip()


def build_structured_text(record: dict[str, Any]) -> str:
    def as_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            return "、".join(str(item) for item in value if item is not None)
        return str(value)

    fields = [
        ("案名", "case_title"),
        ("案号", "case_number"),
        ("法院", "court_name"),
        ("裁判日期", "judgment_date"),
        ("案由", "case_cause"),
        ("程序", "procedure"),
        ("原告", "plaintiffs"),
        ("被告", "defendants"),
        ("第三人", "third_parties"),
        ("原告诉求与事实理由", "plaintiff_claims"),
        ("被告辩称", "defendant_arguments"),
        ("法院查明", "court_found_facts"),
        ("本院认为", "court_reasoning"),
        ("裁判结果", "judgment_result"),
        ("诉讼费", "litigation_fee"),
    ]
    parts = []
    for label, key in fields:
        value = as_text(record.get(key)).strip()
        parts.append(f"【{label}】\n{value if value else '文中未提及'}")
    return "\n\n".join(parts)


def prompt_record_path(output_root: Path, prompt_name: str, task: Stage3Task) -> Path:
    return (
        output_root
        / prompt_name
        / "_CHECKPOINT_RECORDS"
        / task.corpus_name
        / task.folder_id
        / f"{task.record_key}.json"
    )


def prompt_failure_path(output_root: Path, prompt_name: str, task: Stage3Task) -> Path:
    return (
        output_root
        / prompt_name
        / "_CHECKPOINT_FAILURES"
        / task.corpus_name
        / task.folder_id
        / f"{task.record_key}.json"
    )


def terminal_dependency_exists(output_root: Path, prompt_name: str, task: Stage3Task) -> bool:
    return prompt_record_path(output_root, prompt_name, task).exists() or prompt_failure_path(output_root, prompt_name, task).exists()


def dependency_context(output_root: Path, prompt_name: str, task: Stage3Task) -> str:
    success_path = prompt_record_path(output_root, prompt_name, task)
    failure_path = prompt_failure_path(output_root, prompt_name, task)
    success = load_json_object(success_path)
    if success:
        payload = {
            "dependency_prompt": prompt_name,
            "dependency_status": "success",
            "extracted": success.get("extracted", {}),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
    failure = load_json_object(failure_path)
    if failure:
        payload = {
            "dependency_prompt": prompt_name,
            "dependency_status": "failed",
            "error_msg": failure.get("error_msg", ""),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
    payload = {"dependency_prompt": prompt_name, "dependency_status": "missing"}
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_user_prompt(user_template: str, output_root: Path, prompt_name: str, task: Stage3Task) -> str:
    text = build_structured_text(task.record)
    prompt = user_template.replace("{text}", text)

    prompt = prompt.replace(
        "{p01_claim_context}",
        dependency_context(output_root, "p01_punitive_claim_request", task),
    )
    prompt = prompt.replace(
        "{p02_outcome_context}",
        dependency_context(output_root, "p02_punitive_court_outcome", task),
    )
    prompt = prompt.replace(
        "{p03_damage_context}",
        dependency_context(output_root, "p03_damage_amount_calculation", task),
    )
    return prompt


@retry(
    stop=stop_after_attempt(RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=RETRY_MULTIPLIER, min=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT),
    retry=retry_if_exception_type(Exception),
)
def request_completion(system_prompt: str, user_prompt: str) -> str:
    global client
    if not API_KEY:
        raise RuntimeError("STAGE3_API_KEY is not set")
    if client is None:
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


def process_task(prompt_name: str, system_prompt: str, user_template: str, output_root: Path, task: Stage3Task) -> dict[str, Any]:
    success_path = prompt_record_path(output_root, prompt_name, task)
    if success_path.exists() and success_path.stat().st_size > 20:
        return {"status": "skipped", "task": task, "path": str(success_path)}

    try:
        user_prompt = build_user_prompt(user_template, output_root, prompt_name, task)
        response = request_completion(system_prompt, user_prompt)
        extracted = parse_json_object_response(response)
        payload = {
            "stage": "stage3",
            "prompt_name": prompt_name,
            "model": MODEL_NAME,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": {
                "corpus_name": task.corpus_name,
                "folder_id": task.folder_id,
                "source_json_path": str(task.source_json_path),
                "record_index": task.record_index,
                "record_key": task.record_key,
                "origin_filename": task.origin_filename,
                "case_number": task.case_number,
            },
            "extracted": extracted,
        }
        with write_lock:
            write_json(success_path, payload)
        return {"status": "success", "task": task, "path": str(success_path)}
    except Exception as exc:
        failure_path = prompt_failure_path(output_root, prompt_name, task)
        payload = {
            "stage": "stage3",
            "prompt_name": prompt_name,
            "model": MODEL_NAME,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": {
                "corpus_name": task.corpus_name,
                "folder_id": task.folder_id,
                "source_json_path": str(task.source_json_path),
                "record_index": task.record_index,
                "record_key": task.record_key,
                "origin_filename": task.origin_filename,
                "case_number": task.case_number,
            },
            "status": "failed",
            "error_msg": str(exc),
        }
        with write_lock:
            write_json(failure_path, payload)
        return {"status": "failed", "task": task, "path": str(failure_path), "error_msg": str(exc)}


def format_progress(done: int, total: int, success: int, failed: int, skipped: int, started_at: float) -> str:
    if total <= 0:
        return "[------------------------] 0/0   0.0%"
    width = 24
    ratio = done / total
    bar_done = min(width, int(ratio * width))
    bar = "#" * bar_done + "-" * (width - bar_done)
    elapsed = max(time.time() - started_at, 0.001)
    speed = done / elapsed * 60
    return (
        f"[{bar}] {done}/{total} {ratio * 100:5.1f}% | "
        f"success {success} | failed {failed} | skipped {skipped} | {speed:.1f}/min"
    )


def wait_for_dependencies(
    output_root: Path,
    prompt_name: str,
    tasks: list[Stage3Task],
    wait: bool = True,
    interval_seconds: int = 60,
) -> None:
    deps = PROMPT_DEPENDENCIES.get(prompt_name, [])
    if not deps:
        return

    while True:
        missing_by_dep: dict[str, int] = {}
        for dep in deps:
            missing = sum(1 for task in tasks if not terminal_dependency_exists(output_root, dep, task))
            if missing:
                missing_by_dep[dep] = missing
        if not missing_by_dep:
            log(f"Dependencies ready for {prompt_name}: {', '.join(deps)}")
            return
        if not wait:
            log(f"Dependency warning for {prompt_name}: {missing_by_dep}")
            return
        log(f"Waiting dependencies for {prompt_name}: {missing_by_dep}")
        time.sleep(interval_seconds)


def aggregate_prompt_outputs(output_root: Path, prompt_name: str, tasks: list[Stage3Task]) -> dict[str, Any]:
    summary = {
        "prompt_name": prompt_name,
        "total_tasks": len(tasks),
        "success": 0,
        "failed": 0,
        "missing": 0,
        "by_corpus": {},
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    grouped_success: dict[tuple[str, str], list[dict[str, Any]]] = {}
    grouped_failures: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for task in tasks:
        key = (task.corpus_name, task.folder_id)
        success = load_json_object(prompt_record_path(output_root, prompt_name, task))
        failure = load_json_object(prompt_failure_path(output_root, prompt_name, task))
        corpus_info = summary["by_corpus"].setdefault(task.corpus_name, {"success": 0, "failed": 0, "missing": 0})
        if success:
            summary["success"] += 1
            corpus_info["success"] += 1
            grouped_success.setdefault(key, []).append(success)
        elif failure:
            summary["failed"] += 1
            corpus_info["failed"] += 1
            grouped_failures.setdefault(key, []).append(failure)
        else:
            summary["missing"] += 1
            corpus_info["missing"] += 1

    prompt_root = output_root / prompt_name
    for (corpus_name, folder_id), rows in grouped_success.items():
        rows.sort(key=lambda item: (item.get("source", {}).get("record_index", 0), item.get("source", {}).get("origin_filename", "")))
        write_json(prompt_root / corpus_name / f"{folder_id}.json", rows)
    for (corpus_name, folder_id), rows in grouped_failures.items():
        rows.sort(key=lambda item: (item.get("source", {}).get("record_index", 0), item.get("source", {}).get("origin_filename", "")))
        write_json(prompt_root / "_FAILED_RECORDS" / corpus_name / f"{folder_id}.json", rows)

    write_json(prompt_root / "_SUMMARY.json", summary)
    return summary


def run_prompt(
    prompt_path: Path,
    input_roots: list[Path],
    output_root: Path,
    limit: int | None = None,
    wait_dependencies: bool = True,
) -> dict[str, Any]:
    prompt_name = prompt_file_name(prompt_path)
    system_prompt, user_template = load_prompt(prompt_path)
    tasks = selected_tasks(load_stage2_tasks(input_roots), limit)
    wait_for_dependencies(output_root, prompt_name, tasks, wait=wait_dependencies)

    pending = [task for task in tasks if not prompt_record_path(output_root, prompt_name, task).exists()]
    existing_success = len(tasks) - len(pending)
    log("")
    log(f"Prompt {prompt_name}: total {len(tasks)} | existing success {existing_success} | pending {len(pending)}")
    log(f"Model: {MODEL_NAME} | workers: {MAX_WORKERS} | output: {output_root / prompt_name}")
    if not pending:
        summary = aggregate_prompt_outputs(output_root, prompt_name, tasks)
        log(f"Prompt {prompt_name} already complete: {summary}")
        return summary

    success = 0
    failed = 0
    skipped = 0
    done = 0
    started_at = time.time()
    last_log = 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(process_task, prompt_name, system_prompt, user_template, output_root, task): task
            for task in pending
        }
        for future in concurrent.futures.as_completed(future_map):
            result = future.result()
            done += 1
            status = result.get("status")
            if status == "success":
                success += 1
            elif status == "failed":
                failed += 1
            elif status == "skipped":
                skipped += 1

            now = time.time()
            if done == len(pending) or done % 10 == 0 or now - last_log >= 30:
                last_log = now
                log(f"{prompt_name} {format_progress(done, len(pending), success, failed, skipped, started_at)}")
                if status == "failed":
                    task = result.get("task")
                    task_label = task.origin_filename if isinstance(task, Stage3Task) else ""
                    log(f"  Last failure: {task_label} | {result.get('error_msg', '')[:500]}")

    summary = aggregate_prompt_outputs(output_root, prompt_name, tasks)
    log(f"Prompt {prompt_name} summary: {summary}")
    return summary


def run_stage3(
    prompt_paths: list[Path],
    input_roots: list[Path],
    output_root: Path,
    limit: int | None = None,
    wait_dependencies: bool = True,
) -> list[dict[str, Any]]:
    summaries = []
    for prompt_path in prompt_paths:
        summaries.append(
            run_prompt(
                prompt_path=prompt_path,
                input_roots=input_roots,
                output_root=output_root,
                limit=limit,
                wait_dependencies=wait_dependencies,
            )
        )
    return summaries
