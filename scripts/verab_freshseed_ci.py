#!/usr/bin/env python3
"""Reprint every fresh-seed confirmation number cited in the paper (§5.6).

Reads games_bench/data/verab_freshseed_confirm.json and computes, with a
game-cluster paired bootstrap (20,000 resamples, fixed seed):
  - overall paired delta (tgrag-graph minus fair-flat@5), 95% CI
  - per-category paired deltas, 95% CIs
  - Bonferroni-corrected CIs for the categories the paper calls
    significant/replicated.

Bonferroni rule (stated once, applied mechanically): the correction divides
alpha by the number of category-level tests evaluated in that run --- 9 on the
release set (all nine categories), 6 here (the fresh-seed run covers the six
retrieval-exercising categories) --- hence 99.17% CIs on this artifact.

Usage: python scripts/verab_freshseed_ci.py [path-to-artifact]
"""
import argparse, json, random, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser()
_ap.add_argument("artifact", nargs="?", default=str(REPO / "games_bench/data/verab_freshseed_confirm.json"))
_ap.add_argument("--tests", type=int, default=0,
                 help="Bonferroni test count override (paper convention: 9 on the release set, "
                      "which also evaluates three agentic categories; default: categories in artifact)")
_ap.add_argument("--resamples", type=int, default=20000,
                 help="bootstrap resamples (paper's release-set Bonferroni CIs use 200000)")
_ap.add_argument("--tost", action="store_true",
                 help="camera-ready (reviewers R1/R3/R4): 90%% CIs + equivalence at +/-2/5/10 points, and the per-game delta distribution")
_ARGS = _ap.parse_args()
ART = _ARGS.artifact
A_SYS, B_SYS = "tgrag-graph", "fair-flat@5"
B = _ARGS.resamples


def hits_by_game(rows, system, cat=None):
    by = {}
    for r in rows:
        if r["system"] != system or (cat and r["cat"] != cat):
            continue
        by.setdefault(r["gid"], []).append(r["hit"])
    return by


def paired_delta(rows, cat=None, alpha=0.05, seed=0):
    a, b = hits_by_game(rows, A_SYS, cat), hits_by_game(rows, B_SYS, cat)
    games = sorted(set(a) & set(b))
    rng = random.Random(seed)
    n = sum(len(a[g]) for g in games)
    point = (sum(sum(a[g]) for g in games) - sum(sum(b[g]) for g in games)) / n
    ds = []
    for _ in range(B):
        s = [games[rng.randrange(len(games))] for _ in games]
        num = sum(sum(a[g]) - sum(b[g]) for g in s)
        den = sum(len(a[g]) for g in s)
        ds.append(num / den)
    ds.sort()
    return point, ds[int(alpha / 2 * B)], ds[int((1 - alpha / 2) * B) - 1], n


def main():
    d = json.load(open(ART))
    rows = d["rows"]
    cats = sorted({r["cat"] for r in rows})
    k = _ARGS.tests or len(cats)
    alpha_b = 0.05 / k
    games = sorted({r["gid"] for r in rows})
    print(f"artifact: {ART}")
    print(f"games: {len(games)}  categories: {k}  Bonferroni: alpha 0.05/{k} -> {100*(1-alpha_b):.2f}% CIs")

    for sysname in (B_SYS, A_SYS):
        acc = sum(r["hit"] for r in rows if r["system"] == sysname) / sum(1 for r in rows if r["system"] == sysname)
        print(f"  {sysname}: {acc:.3f}")

    p, lo, hi, n = paired_delta(rows)
    print(f"OVERALL paired ({A_SYS} - {B_SYS}): {p:+.3f} [{lo:+.3f}, {hi:+.3f}]  n={n}")
    for c in cats:
        p, lo, hi, n = paired_delta(rows, c)
        pb, lob, hib, _ = paired_delta(rows, c, alpha=alpha_b)
        sig = "excludes 0" if lob > 0 or hib < 0 else "includes 0"
        print(f"  {c:22s} {p:+.3f} 95%[{lo:+.3f}, {hi:+.3f}]  Bonf{100*(1-alpha_b):.2f}%[{lob:+.3f}, {hib:+.3f}] ({sig})  n={n}")

    if _ARGS.tost:
        print("\nTOST via 90% CI (equivalent at margin m iff the 90% CI lies inside [-m, +m]):")
        for c in [None] + cats:
            p, lo, hi, n = paired_delta(rows, c, alpha=0.10)
            eq = {m: (lo > -m / 100 and hi < m / 100) for m in (2, 5, 10)}
            print(f"  {c or 'OVERALL':22s} {p:+.3f} 90%[{lo:+.3f}, {hi:+.3f}] n={n}  equivalent at +/-2/5/10: "
                  + "/".join("yes" if eq[m] else "no" for m in (2, 5, 10)))
        for c in (None, "change_multi"):
            a, b = hits_by_game(rows, A_SYS, c), hits_by_game(rows, B_SYS, c)
            d = sorted((sum(a[g]) - sum(b[g])) / len(a[g]) for g in sorted(set(a) & set(b)))
            k = len(d)
            print(f"per-game delta, {c or 'OVERALL'}: clusters={k} min={d[0]:+.2f} q1={d[k//4]:+.2f} median={d[k//2]:+.2f} "
                  f"q3={d[(3*k)//4]:+.2f} max={d[-1]:+.2f}  games favouring graph/tie/flat: "
                  f"{sum(x > 0 for x in d)}/{sum(x == 0 for x in d)}/{sum(x < 0 for x in d)}")


if __name__ == "__main__":
    main()
