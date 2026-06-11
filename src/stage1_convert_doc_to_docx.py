# -*- coding: utf-8 -*-
"""Batch conversion helpers for DOC judgment files.

The source corpus is stored as data/source/{batch_id}/*.doc. Converted DOCX
files are written to data/source/{batch_id}_docx/*.docx, while failed source
files are copied to data/source/_FAILED_DOC_TO_DOCX/{batch_id}/ for inspection.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


KNOWN_LIBREOFFICE_PATHS = [
    Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
    Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
]

DEFAULT_BATCH_SIZE = 30
DEFAULT_TIMEOUT_SECONDS = 300


@dataclass(frozen=True)
class FolderConversionResult:
    """Conversion result for one source batch folder."""

    folder_id: str
    source_folder: Path
    output_folder: Path
    converted: int
    skipped: int
    failed: int


@dataclass(frozen=True)
class CorpusConversionResult:
    """Aggregate conversion result for the whole source corpus."""

    folders: list[FolderConversionResult]

    @property
    def converted(self) -> int:
        return sum(folder.converted for folder in self.folders)

    @property
    def skipped(self) -> int:
        return sum(folder.skipped for folder in self.folders)

    @property
    def failed(self) -> int:
        return sum(folder.failed for folder in self.folders)


def natural_key(value: str) -> list[object]:
    """Sort names like 2 before 10."""

    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def find_libreoffice(explicit_path: str | None = None) -> Path:
    """Locate LibreOffice's soffice executable."""

    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    env_path = os.getenv("TRADEMARK_LIBREOFFICE_EXE") or os.getenv("LIBREOFFICE_EXE")
    if env_path:
        candidates.append(Path(env_path))

    found = shutil.which("soffice") or shutil.which("libreoffice")
    if found:
        candidates.append(Path(found))

    candidates.extend(KNOWN_LIBREOFFICE_PATHS)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "LibreOffice/soffice was not found. Install LibreOffice or set "
        "TRADEMARK_LIBREOFFICE_EXE to the full path of soffice.exe."
    )


def discover_source_folders(source_root: Path, requested_folders: list[str] | None = None) -> list[tuple[str, Path]]:
    """Discover data/source/{batch_id} folders that contain DOC files."""

    if requested_folders:
        candidates = [(folder_id, source_root / folder_id) for folder_id in requested_folders]
    else:
        source_dirs = [
            path
            for path in source_root.iterdir()
            if path.is_dir() and re.fullmatch(r"\d+", path.name)
        ]
        candidates = [(path.name, path) for path in sorted(source_dirs, key=lambda item: natural_key(item.name))]

    return [
        (folder_id, path)
        for folder_id, path in candidates
        if path.exists() and path.is_dir() and collect_doc_files(path)
    ]


def collect_doc_files(source_folder: Path) -> list[Path]:
    """Collect direct child .doc files from one source folder."""

    return sorted(
        [
            path
            for path in source_folder.iterdir()
            if path.is_file() and path.suffix.lower() == ".doc"
        ],
        key=lambda path: natural_key(path.name),
    )


def chunked(items: list[Path], size: int) -> list[list[Path]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def expected_docx_path(output_folder: Path, doc_path: Path) -> Path:
    return output_folder / f"{doc_path.stem}.docx"


def copy_failed_docs(failed_docs: list[Path], failed_folder: Path) -> None:
    failed_folder.mkdir(parents=True, exist_ok=True)
    for doc_path in failed_docs:
        shutil.copy2(doc_path, failed_folder / doc_path.name)


def plan_folder_conversion(source_folder: Path, output_folder: Path, overwrite: bool) -> tuple[int, int, int]:
    """Return planned converted, skipped, failed counts without touching files."""

    doc_files = collect_doc_files(source_folder)
    pending = [
        doc_path
        for doc_path in doc_files
        if overwrite or not expected_docx_path(output_folder, doc_path).exists()
    ]
    return len(pending), len(doc_files) - len(pending), 0


def convert_folder(
    soffice_path: Path,
    folder_id: str,
    source_folder: Path,
    output_folder: Path,
    failed_root: Path,
    overwrite: bool,
    batch_size: int = DEFAULT_BATCH_SIZE,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> FolderConversionResult:
    """Convert one source folder from DOC to DOCX."""

    doc_files = collect_doc_files(source_folder)
    if not doc_files:
        return FolderConversionResult(folder_id, source_folder, output_folder, 0, 0, 0)

    output_folder.mkdir(parents=True, exist_ok=True)

    pending = [
        doc_path
        for doc_path in doc_files
        if overwrite or not expected_docx_path(output_folder, doc_path).exists()
    ]
    skipped = len(doc_files) - len(pending)
    if not pending:
        return FolderConversionResult(folder_id, source_folder, output_folder, 0, skipped, 0)

    failures: list[Path] = []
    for batch in chunked(pending, batch_size):
        command = [
            str(soffice_path),
            "--headless",
            "--convert-to",
            "docx",
            "--outdir",
            str(output_folder),
            *[str(path) for path in batch],
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )

        missing_outputs = [
            doc_path
            for doc_path in batch
            if not expected_docx_path(output_folder, doc_path).exists()
        ]
        if result.returncode != 0:
            failures.extend(missing_outputs or batch)
        else:
            failures.extend(missing_outputs)

    if failures:
        copy_failed_docs(failures, failed_root / folder_id)

    return FolderConversionResult(
        folder_id=folder_id,
        source_folder=source_folder,
        output_folder=output_folder,
        converted=len(pending) - len(failures),
        skipped=skipped,
        failed=len(failures),
    )


def convert_corpus(
    source_root: Path,
    output_root: Path,
    soffice_path: Path,
    overwrite: bool = False,
    requested_folders: list[str] | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> CorpusConversionResult:
    """Convert all selected source folders."""

    folder_pairs = discover_source_folders(source_root, requested_folders)
    failed_root = output_root / "_FAILED_DOC_TO_DOCX"
    results: list[FolderConversionResult] = []

    for folder_id, source_folder in folder_pairs:
        output_folder = output_root / f"{folder_id}_docx"
        results.append(
            convert_folder(
                soffice_path=soffice_path,
                folder_id=folder_id,
                source_folder=source_folder,
                output_folder=output_folder,
                failed_root=failed_root,
                overwrite=overwrite,
                batch_size=batch_size,
                timeout_seconds=timeout_seconds,
            )
        )

    return CorpusConversionResult(results)
