#!/usr/bin/env python3
"""DETERMINISTIC re-score of a v4_eval.json run (judge-independent).

NOTE (2026-06-11): this v1 scorer is SUPERSEDED by games_bench/v4_score2.py (per-item
accept-variants, digit+word numbers, version-discriminative spans, reenact scorable,
audited FP/FN). v1 is kept unchanged for provenance: it is the scorer that first
exposed the LLM-judge false positives, and the judge-FP finding is reported under
BOTH scorers (33.6% v1 / 27.5% v2) to show scorer-robustness.

WHY THIS EXISTS (both adversarial reviewers, F5/F6): the headline eval scores
LLM-generated answers with an LLM judge — an LLM judging an LLM, bypassing the
benchmark's verifiable log-derived gold. On the reference-following categories the
judge produces FALSE POSITIVES: it credits a topically-similar POINTER-clause answer
(e.g. "...the tie is broken... valued as defined in section 3.1.1") as correct even
though it never states the referenced VALUE the gold requires. This scorer checks,
deterministically, whether each stored answer actually contains the gold's key fact
(the score/actions number, or the §3.2.1 penalty signature). It runs on the already-
stored answers — no new LLM calls. Run: python -m games_bench.v4_det_score
"""
from __future__ import annotations
import json, re, collections
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
       "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen"]


def _has(a: str, w: str) -> bool:
    return re.search(r"\b" + re.escape(w) + r"\b", a.lower()) is not None


def det_ok(ans: str, gold: str, cat: str):
    """True/False if the deterministic key fact is present; None if not scorable."""
    a, g = (ans or "").lower(), (gold or "").lower()
    m = (re.search(r"scores?\s+(\w+)\s+points?", g)
         or re.search(r"exactly\s+(\w+)\s+actions?", g)
         or re.search(r"takes?\s+exactly\s+(\w+)", g))
    if m and m.group(1) in NUM:
        return _has(a, m.group(1))                     # value/actions number must appear
    if cat in ("cross_ref", "implicit_xref"):          # §3.2.1 penalty signature
        return any(s in a for s in ("two highest", "highest-scoring", "highest scoring"))
    if any(s in g for s in ("removed", "repealed", "no such rule")):
        return any(s in a for s in ("repeal", "removed", "no such", "no longer"))
    return None


def main():
    d = json.loads((DATA / "v4_eval.json").read_text())
    rows = d["rows"]
    agg = collections.defaultdict(lambda: [0, 0, 0])
    skipped = 0
    for r in rows:
        o = det_ok(r["ours_ans"], r["gold"], r["category"])
        f = det_ok(r["fair_ans"], r["gold"], r["category"])
        if o is None:
            skipped += 1
            continue
        a = agg[r["category"]]
        a[0] += 1; a[1] += int(bool(o)); a[2] += int(bool(f))
    print(f"DETERMINISTIC re-score of {d.get('n_games', '?')}-game run "
          f"(judge-independent; the answer must contain the gold's key fact):")
    print(f"{'category':<20}{'n':>4}{'OURS':>13}{'FAIR+':>13}")
    to = tf = tn = 0
    for c in ("as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
              "temporal_multi_hop"):
        if c not in agg:
            continue
        n, o, f = agg[c]; to += o; tf += f; tn += n
        print(f"{c:<20}{n:>4}{f'{o}/{n}':>13}{f'{f}/{n}':>13}")
    if tn:
        print("-" * 50)
        print(f"{'TOTAL(scored)':<20}{tn:>4}{f'{to}/{tn}={100*to/tn:.0f}%':>13}"
              f"{f'{tf}/{tn}={100*tf/tn:.0f}%':>13}")
    print(f"(reenact/other text categories not deterministically scored: {skipped} rows)")
    print("\nHONEST READ: OURS and FAIR+ TIE on the directly-answerable value categories "
          "(as_of/change) and BOTH FAIL every reference-following category (cross_ref / "
          "temporal_cross_ref / multi_hop) — the reader reproduces the pointer clause, never "
          "the resolved referenced value. The LLM judge's 'wins' on those categories were "
          "false positives. There is no method advantage over the fair baseline.")


if __name__ == "__main__":
    raise SystemExit(main())
