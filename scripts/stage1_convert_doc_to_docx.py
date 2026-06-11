# -*- coding: utf-8 -*-
"""Stage 1: convert source DOC judgment files to DOCX."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_convert_doc_to_docx import (  # noqa: E402
    convert_corpus,
    discover_source_folders,
    find_libreoffice,
    plan_folder_conversion,
)


DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "data" / "source"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "source"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch convert DOC judgment files to DOCX.")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Source root containing numbered folders. Default: data/source",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root for converted DOCX folders. Default: data/source",
    )
    parser.add_argument(
        "--folders",
        nargs="+",
        help="Only process selected numbered source folders, for example: --folders 1 2 10",
    )
    parser.add_argument("--soffice", help="Full path to LibreOffice soffice.exe.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing DOCX files.")
    parser.add_argument("--dry-run", action="store_true", help="Only print the conversion plan.")
    parser.add_argument("--batch-size", type=int, default=30, help="Number of DOC files per soffice call.")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout seconds per soffice batch.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()

    if not source_root.exists():
        raise SystemExit(f"Source root does not exist: {source_root}")

    folder_pairs = discover_source_folders(source_root, args.folders)
    if not folder_pairs:
        raise SystemExit("No source folders with .doc files were found.")

    print(f"Source root: {source_root}")
    print(f"Output root: {output_root}")
    print(f"Source folders: {len(folder_pairs)}")

    if args.dry_run:
        total_convert = 0
        total_skip = 0
        for folder_id, source_folder in folder_pairs:
            output_folder = output_root / f"{folder_id}_docx"
            planned, skipped, _ = plan_folder_conversion(source_folder, output_folder, args.overwrite)
            total_convert += planned
            total_skip += skipped
            print(f"[{folder_id}] {source_folder.name} -> {output_folder.name}: convert {planned} | skip {skipped}")

        print(f"Dry run complete: convert {total_convert} | skip {total_skip} | fail 0")
        return

    soffice_path = find_libreoffice(args.soffice)
    print(f"Converter: {soffice_path}")

    result = convert_corpus(
        source_root=source_root,
        output_root=output_root,
        soffice_path=soffice_path,
        overwrite=args.overwrite,
        requested_folders=args.folders,
        batch_size=args.batch_size,
        timeout_seconds=args.timeout,
    )

    for folder in result.folders:
        print(
            f"[{folder.folder_id}] {folder.source_folder.name} -> {folder.output_folder.name}: "
            f"convert {folder.converted} | skip {folder.skipped} | fail {folder.failed}"
        )

    print(
        f"Stage 1 complete: convert {result.converted} | "
        f"skip {result.skipped} | fail {result.failed}"
    )
    if result.failed:
        print(f"Failed source copies: {output_root / '_failed'}")


if __name__ == "__main__":
    main()
