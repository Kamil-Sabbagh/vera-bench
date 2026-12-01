#!/usr/bin/env python3
"""CLI wrapper around src.ingestion.sber_ocr.pdf_to_markdown.

Reads the SberOCR endpoint from ``LLMs/secrets.yaml`` (key ``sber_ocr``).

Examples
--------

Single file (looks up SberOCR endpoint from secrets.yaml):

    python scripts/ocr_pdf.py \\
        --pdf-dir data/raw_pdfs/ \\
        --output-dir data/raw_ocr/ \\
        --file-name SNiP_31-01-2003

Custom chunk size + verbose progress:

    python scripts/ocr_pdf.py \\
        --pdf-dir data/raw_pdfs/ \\
        --output-dir data/raw_ocr/ \\
        --file-name big_document \\
        --chunk-size 20 \\
        --verbose
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repo root is importable when run as `python scripts/ocr_pdf.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.sber_ocr import pdf_to_markdown  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run SberOCR over a PDF and save the result as .mmd markdown.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pdf-dir",
        required=True,
        type=Path,
        help="Directory containing the input PDF.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Base output directory. A subdirectory named after the PDF stem "
             "is created here, with the .mmd file inside.",
    )
    parser.add_argument(
        "--file-name",
        required=True,
        type=str,
        help="Document file name (without .pdf extension).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override pages_per_chunk (default: from secrets.yaml, 30).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-chunk progress to stdout.",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help="Override the SberOCR endpoint URL (default: from secrets.yaml).",
    )
    args = parser.parse_args()

    input_path = args.pdf_dir / f"{args.file_name}.pdf"
    try:
        result = pdf_to_markdown(
            input_path,
            output_dir=args.output_dir,
            pages_per_chunk=args.chunk_size,
            detailed_logging=args.verbose,
            endpoint=args.endpoint,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 — surface anything as CLI error
        print(f"OCR failed: {e}", file=sys.stderr)
        return 1

    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
