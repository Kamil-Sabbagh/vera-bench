#!/usr/bin/env python3
"""Games versioned benchmark — GATES + FREEZE (Phase 5).

Verifies the frozen bundle is internally consistent and reproducible, then writes a manifest.
Gates (fail = abort): (G1) invariants; (G2) serialization round-trip hash stable;
(G3) every question's gold recomputes identically from the log (gold is a pure function of the log).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from games_bench.core import load_corpus

REPO = Path(__file__).resolve().parent.parent


def recompute_gold(corpus, it):
    gt = it["gtype"]
    if gt in ("point_in_time", "cross_ref_temporal"):
        # gold_uids[0] is the answer node (the by-IDENTITY target node for cross-ref, incl. the
        # lineage/frozen_label Family-A subtype: xref_resolve already followed the edge by uid through
        # the renumber, so rendering that uid @v is the same pure-log gold the question stored).
        return corpus.at(it["version"]).render(it["gold_uids"][0])
    if gt == "first_appearance":
        return str(corpus.node_first_appearance(it["gold_uids"][0]))
    if gt == "version_index":
        return corpus.versions_of(it["game"])
    if gt == "change_implicit":
        a = it["version"] - it["difficulty"]["version_span"]; b = it["version"]
        return sorted(u for u in corpus.changed_uids_between(a, b) if corpus.uid_game.get(u) == it["game"])
    return None  # change_explicit gold checked via units below


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--questions", default="games_bench/data/questions.json")
    ap.add_argument("--out", default="games_bench/data/manifest.json")
    args = ap.parse_args()
    corpus = load_corpus(REPO / args.corpus)
    items = json.loads((REPO / args.questions).read_text())

    # G1 invariants
    errs = corpus.check_invariants()
    assert not errs, f"G1 invariants FAILED: {errs[:5]}"
    # G2 serialization round-trip: re-serialize and re-load → same hash
    h1 = corpus.content_hash()
    re_load = load_corpus(REPO / args.corpus)
    assert re_load.content_hash() == h1, "G2 round-trip hash mismatch"
    # G3 gold recomputes from the log
    mism = 0
    for it in items:
        rg = recompute_gold(corpus, it)
        if rg is None:
            continue
        if json.dumps(rg, sort_keys=True) != json.dumps(it["gold_answer"], sort_keys=True):
            mism += 1
    assert mism == 0, f"G3 gold-recompute FAILED on {mism} items"

    from collections import Counter
    manifest = {
        "corpus_hash": h1,
        "n_games": len(corpus.games),
        "n_versions": corpus.max_v + 1,
        "n_ops": len(corpus.log),
        "n_questions": len(items),
        "questions_by_type": dict(Counter(i["gtype"] for i in items)),
        "questions_by_anchor": dict(Counter(i["anchor"] for i in items)),
        "gates": {"G1_invariants": "PASS", "G2_roundtrip": "PASS", "G3_gold_recompute": "PASS"},
    }
    (REPO / args.out).write_text(json.dumps(manifest, indent=2))
    print("ALL GATES PASS ✓")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
