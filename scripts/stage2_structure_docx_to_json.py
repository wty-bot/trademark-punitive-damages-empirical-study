# -*- coding: utf-8 -*-
"""Stage 2 command: structure DOCX judgments into source-section JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage2_extract_docx_to_json import MAX_WORKERS as MAIN_MAX_WORKERS  # noqa: E402
from src.stage2_structure_docx_to_json import (  # noqa: E402
    build_tasks as build_main_tasks,
    close_logging as close_main_logging,
    run_stage2_structure as run_main_stage2_structure,
    setup_logging as setup_main_logging,
)
from src.stage2_structure_other_provinces_docx_to_json import (  # noqa: E402
    MAX_WORKERS as OTHER_PROVINCES_MAX_WORKERS,
    build_tasks as build_other_tasks,
    close_logging as close_other_logging,
    run_stage2_structure as run_other_stage2_structure,
    setup_logging as setup_other_logging,
)


DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "data" / "source"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "stage2_structured"
DEFAULT_OTHER_OUTPUT_ROOT = PROJECT_ROOT / "data" / "stage2_structured_other_provinces"
DEFAULT_OTHER_FOLDERS = [str(value) for value in range(49, 137)]


def profile_defaults(profile: str) -> tuple[Path, list[str] | None, int]:
    if profile == "other_provinces":
        return DEFAULT_OTHER_OUTPUT_ROOT, DEFAULT_OTHER_FOLDERS, OTHER_PROVINCES_MAX_WORKERS
    return DEFAULT_OUTPUT_ROOT, None, MAIN_MAX_WORKERS


def resolve_runner(profile: str):
    if profile == "other_provinces":
        return {
            "build_tasks": build_other_tasks,
            "setup_logging": setup_other_logging,
            "close_logging": close_other_logging,
            "run_stage2_structure": run_other_stage2_structure,
        }
    return {
        "build_tasks": build_main_tasks,
        "setup_logging": setup_main_logging,
        "close_logging": close_main_logging,
        "run_stage2_structure": run_main_stage2_structure,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 2 clean structure extraction: DOCX -> structured JSON.")
    parser.add_argument(
        "--profile",
        choices=["main", "other_provinces"],
        default="main",
        help="Built-in Stage2 profile. 'main' writes to data/stage2_structured; 'other_provinces' writes to data/stage2_structured_other_provinces and defaults to folders 49-136.",
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, help="Optional override for the Stage2 output root.")
    parser.add_argument("--folders", nargs="+", help="Only process selected folder ids, e.g. --folders 1 2 10")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--log-file", type=Path, help="Optional override for the progress log file.")
    parser.add_argument("--append-log", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    source_root = args.source_root.resolve()
    default_output_root, default_folders, max_workers = profile_defaults(args.profile)
    output_root = (args.output_root or default_output_root).resolve()
    requested_folders = args.folders if args.folders else default_folders
    log_file = args.log_file.resolve() if args.log_file else output_root / f"stage2_structure_{args.profile}_progress.log"
    runner = resolve_runner(args.profile)

    if not source_root.exists():
        raise SystemExit(f"Source root does not exist: {source_root}")

    if args.dry_run:
        tasks = runner["build_tasks"](source_root, requested_folders)
        print(f"Source root: {source_root}")
        print(f"Output root: {output_root}")
        if requested_folders:
            print(f"Folders: {' '.join(requested_folders[:5])}{' ...' if len(requested_folders) > 5 else ''}")
            print(f"Selected folders: {len(requested_folders)}")
        print(f"Profile: {args.profile}")
        print(f"Concurrent workers: {max_workers}")
        print(f"Discovered DOCX tasks: {len(tasks)}")
        return

    runner["setup_logging"](log_file, append=args.append_log)
    try:
        runner["run_stage2_structure"](
            source_root=source_root,
            output_root=output_root,
            requested_folders=requested_folders,
            resume=not args.no_resume,
        )
    finally:
        runner["close_logging"]()


if __name__ == "__main__":
    main()
