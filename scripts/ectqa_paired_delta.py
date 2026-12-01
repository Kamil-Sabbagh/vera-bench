#!/usr/bin/env python3
"""Paired delta between two ECT-QA arms stored in (possibly different) artifacts.

Joins per-item rows on exact question text (all artifacts share the same 656
questions in the same order; the join is by content, not order, and refuses
mismatches), then reports the paired accuracy delta with:
  - an item-level paired bootstrap 95% CI (10,000 resamples, fixed seed), and
  - a by-company cluster paired bootstrap 95% CI (companies from
    games_bench/data/ectqa_companies.json; multi-company questions form
    composite clusters, matching scripts/tgrag_ci.py).

Written for the post-audit revision: the paper's TG-RAG-vs-naive comparison
must rest on a paired test, not CI overlap (adversarial review P0-A).

Usage:
  python scripts/ectqa_paired_delta.py \
      --a games_bench/data/tgrag_ectqa_tgragclean_deepseek_e5-large.json --field-a tgrag \
      --b games_bench/data/tgrag_ectqa_vtext_deepseek_e5-large.json --field-b naive
"""
import argparse, json, random, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMPANIES = json.loads((REPO / "games_bench/data/ectqa_companies.json").read_text())


def _company(q: str) -> str:
    hits = sorted({c for c in COMPANIES if re.search(re.escape(c), q, re.I)})
    return " + ".join(hits) if hits else "_none"


def load(path: str, field: str) -> dict:
    d = json.load(open(path))
    out = {}
    for r in d["rows"]:
        if field in r:
            out[r["q"]] = float(r[field]["correct"])
    return out


def paired_ci(deltas_by_key, B=10000, seed=0):
    keys = sorted(deltas_by_key)
    rng = random.Random(seed)
    point = sum(sum(deltas_by_key[k]) for k in keys) / sum(len(deltas_by_key[k]) for k in keys)
    ds = []
    for _ in range(B):
        s = [keys[rng.randrange(len(keys))] for _ in keys]
        num = sum(sum(deltas_by_key[k]) for k in s)
        den = sum(len(deltas_by_key[k]) for k in s)
        ds.append(num / den)
    ds.sort()
    return point, ds[int(0.025 * B)], ds[int(0.975 * B) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--field-a", required=True)
    ap.add_argument("--b", required=True); ap.add_argument("--field-b", required=True)
    args = ap.parse_args()

    A, Bv = load(args.a, args.field_a), load(args.b, args.field_b)
    common = set(A) & set(Bv)
    dropped = (len(A) - len(common)) + (len(Bv) - len(common))
    if dropped:
        print(f"note: pairing on {len(common)} common questions ({dropped} rows present in only one arm dropped)")
    A = {q: A[q] for q in common}
    Bv = {q: Bv[q] for q in common}
    qs = sorted(A)

    deltas = {q: A[q] - Bv[q] for q in qs}
    a_better = sum(1 for q in qs if deltas[q] > 0)
    b_better = sum(1 for q in qs if deltas[q] < 0)
    tied = len(qs) - a_better - b_better

    item = {q: [deltas[q]] for q in qs}
    p_i, lo_i, hi_i = paired_ci(item)
    clus = {}
    for q in qs:
        clus.setdefault(_company(q), []).append(deltas[q])
    p_c, lo_c, hi_c = paired_ci(clus)

    acc_a = sum(A.values()) / len(qs); acc_b = sum(Bv.values()) / len(qs)
    print(f"n={len(qs)}  {args.field_a}={acc_a:.3f}  {args.field_b}={acc_b:.3f}")
    print(f"per-item sign: {args.field_a} better on {a_better}, {args.field_b} better on {b_better}, tied {tied} (correct may be fractional)")
    print(f"paired delta ({args.field_a} - {args.field_b}), item bootstrap:    {p_i:+.3f} [{lo_i:+.3f}, {hi_i:+.3f}]")
    print(f"paired delta ({args.field_a} - {args.field_b}), company clusters ({len(clus)}): {p_c:+.3f} [{lo_c:+.3f}, {hi_c:+.3f}]")


if __name__ == "__main__":
    main()
