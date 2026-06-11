# -*- coding: utf-8 -*-
"""Stage4 phase 6: unified identification-check entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage4_phase6_checks import (  # noqa: E402
    read_analysis_dataset,
    run_check_1,
    run_check_2,
    run_check_3,
    run_check_4,
    run_check_5,
    summarize_checks,
)


CHECK_RUNNERS = {
    "c1": lambda df: run_check_1(df),
    "c2": lambda df: run_check_2(df),
    "c3": lambda df: run_check_3(df),
    "c4": lambda df: run_check_4(df),
    "c5": lambda df: run_check_5(df),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage4 phase 6 identification checks. Use one public entrypoint and choose checks by parameter."
    )
    parser.add_argument("--checks", nargs="+", choices=sorted(CHECK_RUNNERS), help="Checks to run, e.g. --checks c1 c3 c5")
    parser.add_argument("--all", action="store_true", help="Run all identification checks c1-c5.")
    parser.add_argument("--with-summary", action="store_true", help="Write the summary table after selected checks finish.")
    parser.add_argument("--skip-summary", action="store_true", help="Do not write the summary table.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    selected = sorted(CHECK_RUNNERS) if args.all or not args.checks else args.checks
    df = read_analysis_dataset()

    for check in selected:
        CHECK_RUNNERS[check](df)
        print(f"Completed {check}")

    should_summarize = args.with_summary or (args.all and not args.skip_summary)
    if should_summarize and not args.skip_summary:
        summarize_checks()
        print("Completed summary")


if __name__ == "__main__":
    main()
