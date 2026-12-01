#!/usr/bin/env python3
"""Ingest the Russian СП construction corpus into Neo4j (one command).

Runs the documented build sequence end to end:

  1. load_sp_corpus(ocr_dir)            — parse .mmd → Neo4j (Norm/Component/CTV/…)
  2. ingest_synthetic_changes.py        — apply the synthetic amendments (v2 CTVs)
  3. build_sp_hierarchical_embeddings   — 3-level embeddings (.npz)
  4. build_sp_networkx_cache            — NetworkX cache (dense_rag baseline)

Connection is read from the environment (NEO4J_URI / NEO4J_USER /
NEO4J_PASSWORD); see .env.example. The OCR source (Construction_Documents/ocr/
*.mmd) is NOT redistributed in this repo — place the corpus there first, or
restore a provided Neo4j dump and skip this script.

Usage:
  python scripts/ingest_construction_corpus.py                      # full sequence
  python scripts/ingest_construction_corpus.py --ocr-dir DIR        # custom corpus dir
  python scripts/ingest_construction_corpus.py --graph-only         # step 1 only
  python scripts/ingest_construction_corpus.py --skip-synthetic     # steps 1,3,4
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

try:
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
except Exception:
    pass  # dotenv is optional; env vars may be set in the shell instead


def _run_script(rel: str) -> None:
    """Run another repo script with the same interpreter; raise on failure."""
    path = REPO / rel
    print(f"\n=== running {rel} ===", flush=True)
    subprocess.run([sys.executable, str(path)], cwd=REPO, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ocr-dir", default="Construction_Documents/ocr",
                    help="Directory of .mmd OCR files (default: %(default)s)")
    ap.add_argument("--graph-only", action="store_true",
                    help="Only step 1 (parse + load Neo4j); skip synthetic + indexes")
    ap.add_argument("--skip-synthetic", action="store_true",
                    help="Skip the synthetic-amendment step (keep graph + indexes)")
    args = ap.parse_args()

    ocr = REPO / args.ocr_dir
    if not ocr.exists() or not any(ocr.glob("*.mmd")):
        print(f"ERROR: no .mmd files in {ocr}\n"
              f"The СП corpus is not shipped in this repo. Place the OCR output "
              f"there (or restore a Neo4j dump and skip this script).",
              file=sys.stderr)
        return 2

    from src.ingestion.sp_graph_loader import load_sp_corpus
    print("=== step 1/4: load_sp_corpus (parse .mmd → Neo4j) ===", flush=True)
    stats = load_sp_corpus(ocr_dir=str(ocr), wipe=True, detailed_logging=False)
    print("loaded:", stats, flush=True)

    if args.graph_only:
        print("\n--graph-only: done (skipped synthetic + indexes).")
        return 0

    if not args.skip_synthetic:
        _run_script("scripts/ingest_synthetic_changes.py")

    _run_script("scripts/build_sp_hierarchical_embeddings.py")
    _run_script("scripts/build_sp_networkx_cache.py")

    print("\n✓ Ingestion complete. Start the app:\n"
          "    streamlit run app_construction.py --server.port 8502")
    return 0


if __name__ == "__main__":
    sys.exit(main())
