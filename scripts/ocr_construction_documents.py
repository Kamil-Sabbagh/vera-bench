#!/usr/bin/env python3
"""Batch-OCR everything in Construction_Documents/pdf/ → Construction_Documents/ocr/

Each PDF in ``pdf/`` becomes ``ocr/{stem}.mmd`` (flat layout). The default
SberOCR pipeline (`scripts/ocr_pdf.py`) creates a per-stem subdirectory;
this script flattens the result.

Skips PDFs whose .mmd output already exists unless ``--force`` is given.
Useful when you re-run after adding new PDFs.

Usage::

    .venv/bin/python scripts/ocr_construction_documents.py
    .venv/bin/python scripts/ocr_construction_documents.py --force --verbose
    .venv/bin/python scripts/ocr_construction_documents.py --only "SP-54"

Exit codes
----------
0  all PDFs processed (or already cached)
1  at least one PDF failed; a summary is printed
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

# Repo root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.sber_ocr import pdf_to_markdown  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PDF_DIR = REPO / "Construction_Documents" / "pdf"
OCR_DIR = REPO / "Construction_Documents" / "ocr"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                       formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true",
                        help="Re-OCR even if the .mmd output already exists.")
    parser.add_argument("--verbose", action="store_true",
                        help="Forward per-chunk progress from sber_ocr.")
    parser.add_argument("--only", type=str, default=None,
                        help="Process only PDFs whose stem matches this substring.")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR,
                        help="Override the PDF source directory.")
    parser.add_argument("--ocr-dir", type=Path, default=OCR_DIR,
                        help="Override the OCR output directory.")
    args = parser.parse_args()

    if not args.pdf_dir.is_dir():
        print(f"PDF directory not found: {args.pdf_dir}", file=sys.stderr)
        return 1
    args.ocr_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if args.only:
        pdfs = [p for p in pdfs if args.only in p.stem]
    if not pdfs:
        print(f"No PDFs found in {args.pdf_dir}"
              + (f" matching '{args.only}'" if args.only else ""),
              file=sys.stderr)
        return 1

    print(f"Found {len(pdfs)} PDF(s) under {args.pdf_dir}")
    print(f"Output: {args.ocr_dir}")
    print()

    successes: list[str] = []
    skipped: list[str] = []
    failures: list[tuple[str, str]] = []

    for pdf in pdfs:
        stem = pdf.stem
        target = args.ocr_dir / f"{stem}.mmd"

        if target.exists() and not args.force:
            print(f"[skip]   {stem}  → {target.name} already exists")
            skipped.append(stem)
            continue

        # sber_ocr writes to {output_dir}/{stem}/{stem}.mmd. Run it against a
        # temp dir, then move the .mmd to the flat target path.
        with tempfile.TemporaryDirectory(prefix="sber_ocr_") as tmp:
            try:
                produced = pdf_to_markdown(
                    pdf,
                    output_dir=tmp,
                    detailed_logging=args.verbose,
                )
                # produced == {tmp}/{stem}/{stem}.mmd
                shutil.move(str(produced), str(target))
                print(f"[ok]     {stem}  → {target}")
                successes.append(stem)
            except Exception as e:  # noqa: BLE001
                print(f"[FAILED] {stem}  → {e}")
                failures.append((stem, str(e)))
                continue

    print()
    print(f"Summary: {len(successes)} ok, {len(skipped)} skipped, {len(failures)} failed")
    if failures:
        print()
        print("Failures:")
        for stem, msg in failures:
            print(f"  - {stem}: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
