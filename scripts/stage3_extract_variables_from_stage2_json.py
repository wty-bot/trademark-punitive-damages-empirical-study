# -*- coding: utf-8 -*-
"""Stage 3 command: extract research variables from Stage2 structured JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage3_extract_variables_from_stage2_json import (  # noqa: E402
    close_logging,
    load_stage2_tasks,
    run_stage3,
    setup_logging,
)


DEFAULT_INPUT_ROOTS = [
    PROJECT_ROOT / "data" / "stage2_structured",
    PROJECT_ROOT / "data" / "stage2_structured_other_provinces",
]
DEFAULT_PROMPT_ROOT = PROJECT_ROOT / "docx" / "stage3_prompts"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "stage3_variables"
DEFAULT_P05_PROMPT_ROOT = PROJECT_ROOT / "docx" / "prompts" / "stage3_prompts"
PROFILE_DEFAULT_PROMPTS = {
    "standard": None,
    "p05": ["p05_exposure_grouping"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 3: Stage2 structured JSON -> research variables via LLM.")
    parser.add_argument(
        "--profile",
        choices=["standard", "p05"],
        default="standard",
        help="Built-in Stage3 profile. 'standard' is the general variable-extraction entry; 'p05' runs the exposure-grouping workflow through the same entry script.",
    )
    parser.add_argument(
        "--input-roots",
        nargs="+",
        type=Path,
        default=DEFAULT_INPUT_ROOTS,
        help="Stage2 JSON roots. Default: data/stage2_structured and data/stage2_structured_other_provinces.",
    )
    parser.add_argument(
        "--prompt-root",
        type=Path,
        help="Folder containing p*.txt prompt files. Defaults to docx/stage3_prompts for standard mode and docx/prompts/stage3_prompts for p05 mode.",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        help="Prompt names without .txt, for example: p01_punitive_claim_request p02_punitive_court_outcome. Omit this in --profile p05 to use p05_exposure_grouping by default.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Stage3 variable output root. Default: data/stage3_variables.",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N records, for probes.")
    parser.add_argument("--dry-run", action="store_true", help="Print task counts and prompt files without running API calls.")
    parser.add_argument("--no-wait-dependencies", action="store_true", help="Do not wait for dependency prompts.")
    parser.add_argument("--log-file", type=Path, help="Optional UTF-8 progress log path.")
    parser.add_argument("--append-log", action="store_true", help="Append to the log file.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    input_roots = [path.resolve() for path in args.input_roots]
    prompt_root = (args.prompt_root or (DEFAULT_P05_PROMPT_ROOT if args.profile == "p05" else DEFAULT_PROMPT_ROOT)).resolve()
    output_root = args.output_root.resolve()
    prompts = args.prompts or PROFILE_DEFAULT_PROMPTS[args.profile]
    if not prompts:
        raise SystemExit("At least one prompt is required. Use --prompts ... or select --profile p05.")
    prompt_paths = [prompt_root / f"{prompt}.txt" for prompt in prompts]

    for prompt_path in prompt_paths:
        if not prompt_path.exists():
            raise SystemExit(f"Prompt file does not exist: {prompt_path}")

    if args.dry_run:
        tasks = load_stage2_tasks(input_roots)
        if args.limit:
            tasks = tasks[: args.limit]
        print(f"Input roots: {', '.join(str(path) for path in input_roots)}")
        print(f"Output root: {output_root}")
        print(f"Profile: {args.profile}")
        print(f"Prompt files: {', '.join(str(path) for path in prompt_paths)}")
        print(f"Stage2 records: {len(tasks)}")
        return

    setup_logging(args.log_file, append=args.append_log)
    try:
        run_stage3(
            prompt_paths=prompt_paths,
            input_roots=input_roots,
            output_root=output_root,
            limit=args.limit,
            wait_dependencies=not args.no_wait_dependencies,
        )
    finally:
        close_logging()


if __name__ == "__main__":
    main()
