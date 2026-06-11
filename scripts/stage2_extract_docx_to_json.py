# -*- coding: utf-8 -*-
"""Stage 2 command: extract structured JSON from converted DOCX judgments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage2_extract_docx_to_json import (  # noqa: E402
    MAX_WORKERS,
    build_tasks,
    close_logging,
    run_stage2,
    setup_logging,
)


DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "data" / "source"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 2: DOCX judgments -> structured JSON via LLM.")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Source root containing *_docx folders. Default: data/source",
    )
    parser.add_argument(
        "--output-json-root",
        type=Path,
        required=True,
        help="Required output folder for stage2 JSON files.",
    )
    parser.add_argument(
        "--folders",
        nargs="+",
        help="Only process selected folder ids, for example: --folders 1 2 10",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print the pending task count.")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip folders whose JSON already exists.")
    parser.add_argument("--log-file", type=Path, help="Optional UTF-8 progress log path.")
    parser.add_argument("--append-log", action="store_true", help="Append to the log file.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    source_root = args.source_root.resolve()
    output_json_root = args.output_json_root.resolve()

    if not source_root.exists():
        raise SystemExit(f"Source root does not exist: {source_root}")

    if args.dry_run:
        tasks = build_tasks(source_root, args.folders)
        print(f"Source root: {source_root}")
        print(f"Output JSON root: {output_json_root}")
        print(f"Concurrent workers: {MAX_WORKERS}")
        print(f"Discovered DOCX tasks: {len(tasks)}")
        return

    setup_logging(args.log_file, append=args.append_log)
    try:
        run_stage2(
            source_root=source_root,
            output_json_root=output_json_root,
            requested_folders=args.folders,
            resume=not args.no_resume,
        )
    finally:
        close_logging()


if __name__ == "__main__":
    main()
