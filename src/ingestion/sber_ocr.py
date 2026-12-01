"""SberOCR client — PDF → markdown (.mmd) via Sber's hosted OCR service.

Mirrors the configuration pattern of ``src/llm_client.py``: endpoint comes
from ``LLMs/secrets.yaml`` under the ``sber_ocr`` key. The endpoint is
reached directly via plain HTTP — no SSH tunnel needed.

Public entry point::

    from src.ingestion.sber_ocr import pdf_to_markdown

    mmd_path = pdf_to_markdown("path/to/document.pdf",
                                output_dir="data/raw_ocr/",
                                detailed_logging=True)

Original example: ``sberOCR_example.py`` (slimmed down here — argparse +
.env loading + module-level config moved into ``scripts/ocr_pdf.py`` and
``LLMs/secrets.yaml``).
"""
from __future__ import annotations

import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests
import yaml
from pypdf import PdfReader, PdfWriter

logger = logging.getLogger(__name__)

_SECRETS_PATH = Path(__file__).parent.parent.parent / "LLMs" / "secrets.yaml"

# Defaults if not overridden in secrets.yaml.
_DEFAULT_PAGES_PER_CHUNK = 30      # SberOCR's per-request page limit
_DEFAULT_TIMEOUT_S = 300            # per-chunk POST timeout


def _load_sber_ocr_config() -> dict:
    """Load the ``sber_ocr`` block from ``LLMs/secrets.yaml``.

    Returns a dict with keys ``endpoint`` (required), ``pages_per_chunk``
    (optional, default 30), ``timeout_s`` (optional, default 300).

    Raises:
        RuntimeError: if secrets.yaml is missing or the ``sber_ocr`` block
            is absent.
    """
    try:
        cfg = yaml.safe_load(_SECRETS_PATH.read_text()) or {}
    except FileNotFoundError as e:
        raise RuntimeError(
            f"LLM secrets not found at {_SECRETS_PATH}. "
            "Copy LLMs/secrets.yaml.template to LLMs/secrets.yaml and fill in "
            "the `sber_ocr` block. See LLMs/README.md for setup."
        ) from e
    sber = cfg.get("sber_ocr")
    if not sber or not sber.get("endpoint"):
        raise RuntimeError(
            "`sber_ocr.endpoint` not configured in LLMs/secrets.yaml. "
            "Add the SberOCR /predict URL to the `sber_ocr` block."
        )
    return sber


def pdf_to_markdown(
    input_path: str | Path,
    output_dir: str | Path = "output",
    *,
    pages_per_chunk: Optional[int] = None,
    detailed_logging: bool = False,
    endpoint: Optional[str] = None,
    timeout_s: Optional[int] = None,
) -> Path:
    """Send a PDF to SberOCR and write the markdown response to a .mmd file.

    Files larger than ``pages_per_chunk`` are processed in chunks and
    concatenated into a single ``.mmd``. Each chunk's response is appended
    page-by-page with a ``# Page N`` header per page (1-indexed, global).

    Args:
        input_path: Path to the input PDF.
        output_dir: Directory for the output. A subdirectory named after
            the PDF stem is created inside; the .mmd file lives at
            ``{output_dir}/{stem}/{stem}.mmd``.
        pages_per_chunk: Override the per-chunk page limit. Defaults to the
            value in ``secrets.yaml`` or 30.
        detailed_logging: If True, prints progress lines to stdout.
        endpoint: Override the SberOCR endpoint URL. Defaults to the value
            in ``secrets.yaml``. Useful for testing against a staging URL.
        timeout_s: Override the per-chunk POST timeout in seconds.

    Returns:
        Absolute path to the written .mmd file.

    Raises:
        FileNotFoundError: input PDF missing.
        ValueError: input is not a .pdf.
        requests.HTTPError: SberOCR returned a non-2xx response.
        RuntimeError: configuration missing.
    """
    cfg = _load_sber_ocr_config()
    endpoint = endpoint or cfg["endpoint"]
    pages_per_chunk = pages_per_chunk or cfg.get(
        "pages_per_chunk", _DEFAULT_PAGES_PER_CHUNK
    )
    timeout_s = timeout_s or cfg.get("timeout_s", _DEFAULT_TIMEOUT_S)

    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"PDF not found: {input_path}")
    if input_file.suffix.lower() != ".pdf":
        raise ValueError(f"Expected .pdf, got: {input_file.suffix}")

    stem = input_file.stem
    out_dir = Path(output_dir) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    output_file = out_dir / f"{stem}.mmd"

    reader = PdfReader(str(input_file))
    total_pages = len(reader.pages)
    num_chunks = (total_pages + pages_per_chunk - 1) // pages_per_chunk

    if detailed_logging:
        print(f"[sber_ocr] {stem}: {total_pages} pages in {num_chunks} chunks "
              f"(max {pages_per_chunk}/chunk)")

    with tempfile.TemporaryDirectory() as tmp_dir, \
         open(output_file, "w", encoding="utf-8") as out_f:
        for chunk_idx in range(num_chunks):
            start = chunk_idx * pages_per_chunk
            end = min(start + pages_per_chunk, total_pages)

            # Build per-chunk PDF
            writer = PdfWriter()
            for page in reader.pages[start:end]:
                writer.add_page(page)
            chunk_path = Path(tmp_dir) / f"chunk_{chunk_idx}.pdf"
            with open(chunk_path, "wb") as chunk_f:
                writer.write(chunk_f)

            # Per-chunk request metadata
            ts = datetime.now().strftime("%Y%m%d%H%M%S")
            msg_id = f"id{ts}_{chunk_idx}"
            work_id = f"workid{ts}_{chunk_idx}"
            msg_tm = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            predict_params = json.dumps({
                "msgId": msg_id,
                "workId": work_id,
                "msgTm": msg_tm,
            })

            if detailed_logging:
                print(f"[sber_ocr] chunk {chunk_idx+1}/{num_chunks}: "
                      f"pages {start+1}-{end}")

            with open(chunk_path, "rb") as f:
                files = {
                    "structuredDocument": (chunk_path.name, f, "application/pdf"),
                }
                data = {"predictParams": predict_params}
                response = requests.post(
                    endpoint, files=files, data=data, timeout=timeout_s,
                )

            response.raise_for_status()
            payload = response.json()
            try:
                pages = payload["modelOCR"]["pages"]
            except (KeyError, TypeError) as e:
                raise RuntimeError(
                    f"SberOCR response shape unexpected on chunk {chunk_idx+1}: "
                    f"got keys {list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}"
                ) from e

            for page in pages:
                # SberOCR returns page_idx 0-indexed within the chunk;
                # remap to 1-indexed global page number.
                global_page = start + page["page_idx"] + 1
                out_f.write(f"# Page {global_page}\n\n"
                            f"{page['markdown']['content']}\n\n")

            if detailed_logging:
                print(f"[sber_ocr]   chunk {chunk_idx+1} done "
                      f"({len(pages)} pages)")

    if detailed_logging:
        print(f"[sber_ocr] wrote {output_file} ({total_pages} pages total)")
    return output_file.resolve()
