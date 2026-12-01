"""Aggregate scores per (system, split, question_type) — prints a Markdown table.

Reads:  data/benchmark_synth/results/<system>_<split>.json
Output: stdout table

Usage:
    .venv/bin/python3 scripts/summarize_synthetic_results.py
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "data" / "benchmark_synth" / "results"


def main() -> int:
    if not RESULTS.exists():
        print("no results dir", file=sys.stderr)
        return 1

    # table[(system, split, qtype)] = list[float]
    table: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    systems_seen: set[str] = set()
    splits_seen: set[str] = set()
    qtypes_seen: set[str] = set()

    for p in sorted(RESULTS.glob("*.json")):
        # Filename pattern: <system>_<split>.json
        stem = p.stem
        if "_" not in stem:
            continue
        sys_, split = stem.rsplit("_", 1)
        systems_seen.add(sys_)
        splits_seen.add(split)
        for row in json.loads(p.read_text(encoding="utf-8")):
            qt = row["question_type"]
            score = float(row["score"])
            qtypes_seen.add(qt)
            table[(sys_, split, qt)].append(score)
            table[(sys_, split, "ALL")].append(score)

    systems = sorted(systems_seen)
    splits = sorted(splits_seen)
    # Order question types: known order first, then any others
    known_qt = ["temporal", "cross_reference", "topical_current",
                "syntactical", "refusal"]
    qtypes_ordered = [q for q in known_qt if q in qtypes_seen]
    qtypes_ordered += sorted(qtypes_seen - set(known_qt))
    qtypes_ordered.append("ALL")

    # Print one table per split
    for split in splits:
        rows = [(sys_, qt, table.get((sys_, split, qt), []))
                for sys_ in systems for qt in qtypes_ordered]
        if not any(scores for _, _, scores in rows):
            continue

        print(f"\n### Split: **{split}** (n_per_system = ", end="")
        any_sys_total = next(
            len(table.get((s, split, "ALL"), [])) for s in systems
            if (s, split, "ALL") in table
        )
        print(f"{any_sys_total})\n")

        # Header
        head = ["system"] + qtypes_ordered
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join(["---"] * len(head)) + "|")
        for sys_ in systems:
            cells = [sys_]
            for qt in qtypes_ordered:
                scores = table.get((sys_, split, qt), [])
                if not scores:
                    cells.append("—")
                else:
                    mean = sum(scores) / len(scores)
                    cells.append(f"{mean:.3f} (n={len(scores)})")
            print("| " + " | ".join(cells) + " |")

    # Also print a compact "vs" line: TAPIR vs each baseline on the synth ALL
    print("\n### Headline: TAPIR vs baselines (mean over ALL synth rows)\n")
    for split in splits:
        if "tapir" in systems:
            tapir = table.get(("tapir", split, "ALL"), [])
            if not tapir:
                continue
            tapir_mean = sum(tapir) / len(tapir)
            others = {s: table.get((s, split, "ALL"), []) for s in systems if s != "tapir"}
            line_parts = [f"split={split}", f"TAPIR={tapir_mean:.3f}"]
            for s, scores in others.items():
                if scores:
                    m = sum(scores) / len(scores)
                    delta = tapir_mean - m
                    line_parts.append(f"{s}={m:.3f}  (Δ={delta:+.3f})")
            print("  " + " | ".join(line_parts))

    return 0


if __name__ == "__main__":
    sys.exit(main())
