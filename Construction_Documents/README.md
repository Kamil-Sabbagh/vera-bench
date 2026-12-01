# Construction Documents (Russian SP — Своды правил)

A small corpus of Russian construction-standard PDFs collected for the
**construction-standards** track of this project (a planned secondary
domain for the SAT-Graph-RAG / TAPIR architecture beyond the Brazilian
Constitution).

## Folder layout

```
Construction_Documents/
├── README.md       ← this file
├── pdf/            ← source PDFs (11 files, ~72 MB total)
└── ocr/            ← extracted markdown (.mmd), one file per PDF, produced
                      by scripts/ocr_pdf.py (SberOCR pipeline). Initially empty.
```

## Source PDFs

| File | Size | Notes |
|---|---|---|
| `SP-54.pdf` | 30 MB | Главный документ — СП 54.13330 «Здания жилые многоквартирные» |
| `Izm1-k-SP-54.pdf` | 9 MB | Изменение №1 к СП 54 |
| `Izm2-k-SP-54.pdf` | 2 MB | Изменение №2 к СП 54 |
| `Izm3-k-SP-54.pdf` | 7 MB | Изменение №3 к СП 54 |
| `СП 541.pdf` | 1.6 MB | СП 541 |
| `СП 542.pdf` | 1.0 MB | СП 542 |
| `СП 544.pdf` | 2.6 MB | СП 544 |
| `СП 545.pdf` | 5.4 MB | СП 545 |
| `СП 546.pdf` | 11 MB | СП 546 |
| `СП 547.pdf` | 1.3 MB | СП 547 |
| `СП Стройконтроль_регистрация.pdf` | 1.7 MB | СП по стройконтролю |

Filenames preserve the canonical Cyrillic naming where applicable.

## OCR — how to extract text

The repo ships with a SberOCR integration. To convert a single PDF:

```bash
.venv/bin/python scripts/ocr_pdf.py \
    --pdf-dir Construction_Documents/pdf \
    --output-dir Construction_Documents/ocr_tmp \
    --file-name "SP-54" \
    --verbose
```

`scripts/ocr_pdf.py` creates a subdirectory per stem (e.g.
`Construction_Documents/ocr_tmp/SP-54/SP-54.mmd`). For this corpus we
flatten to `Construction_Documents/ocr/{stem}.mmd` — use
`scripts/ocr_construction_documents.sh` to batch-OCR everything in
`pdf/` with that layout.

## License / provenance

These PDFs are public Russian construction standards (Свод правил). They
are **not** redistributed via the repo's public release — this directory
is gitignored. To reproduce the work, obtain the documents independently
from `https://www.faufcc.ru/` or any official источник.
