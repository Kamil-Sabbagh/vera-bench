#!/usr/bin/env python3
"""File-based ingestion (robustness for REAL data): parse the materialized per-version snapshot
files (corpus_files/<game>/v<k>.md) back into retrievable units — exactly as a real RAG would ingest
separate edition files — and VERIFY they reproduce the internal replay (round-trip robustness).

This proves the benchmark's ingestion does not depend on a clean in-memory structure: feeding the
system the on-disk per-version documents yields the same units the gold is computed against.
"""
from __future__ import annotations
import argparse, re
from pathlib import Path
from games_bench.core import load_corpus

REPO = Path(__file__).resolve().parent.parent


def parse_snapshot_file(path):
    """Parse a v<k>.md edition file -> {label: text}. Mirrors how a real ingester would chunk by §heading."""
    text = path.read_text()
    units = {}
    cur_label, cur_body = None, []
    for ln in text.split("\n"):
        m = re.match(r"^###\s+§(\S+)\s*$", ln)
        if m:                                   # new section heading
            if cur_label is not None:
                units[cur_label] = "\n".join(cur_body).strip()
            cur_label, cur_body = m.group(1), []
        elif re.match(r"^##\s", ln):            # chapter heading → ends current section body
            if cur_label is not None:
                units[cur_label] = "\n".join(cur_body).strip()
            cur_label, cur_body = None, []
        elif cur_label is not None:
            cur_body.append(ln)
    if cur_label is not None:
        units[cur_label] = "\n".join(cur_body).strip()
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--files", default="games_bench/data/corpus_files")
    args = ap.parse_args()
    corpus = load_corpus(REPO / args.corpus)
    files = REPO / args.files

    total_units = mism = checked = 0
    for game in corpus.games:
        for v in range(corpus.max_v + 1):
            f = files / game / f"v{v}.md"
            parsed = parse_snapshot_file(f)            # what a real ingester reads from disk
            snap = corpus.at(v)                        # the internal replay (ground-truth)
            internal = {snap.nodes[u]["label"]: snap.render(u)
                        for u in snap.nodes if snap.nodes[u]["game"] == game and snap.nodes[u]["kind"] != "chapter"}
            checked += 1
            total_units += len(internal)
            # compare label sets and text per label
            if set(parsed) != set(internal):
                mism += len(set(parsed) ^ set(internal))
                continue
            for lbl, txt in internal.items():
                if parsed.get(lbl, "").strip() != txt.strip():
                    mism += 1
    print(f"file-based ingestion check: parsed {checked} per-version edition files, {total_units} units")
    if mism == 0:
        print("✅ ROBUST: on-disk per-version files reproduce the internal replay EXACTLY "
              "(parse(render)==tree). Ingestion is correct on real-data-shaped (separate-file) input.")
    else:
        print(f"❌ {mism} unit mismatches between files and internal replay — investigate parser/renderer.")
        raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit(main())
