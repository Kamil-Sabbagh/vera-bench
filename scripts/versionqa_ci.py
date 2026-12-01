#!/usr/bin/env python3
"""Bootstrap confidence intervals + paired tests for a VersionQA dump.

With n=10-20 per category, a single-run aggregate is dangerously noisy. This computes
per-system accuracy with 95% bootstrap CIs, and paired-difference CIs for the contrasts
that matter (ours-routed vs ours-flat; ours-routed vs Baseline), so we know what's real.

Usage: .venv/bin/python3 scripts/versionqa_ci.py external_benchmarks/_vqa_dump_te3-small_deepseek_cs1800_k15.json
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
import numpy as np

SYS = ["Baseline", "GraphRAG", "VersionRAG", "ours-flat", "ours-routed"]
B = 5000  # bootstrap iterations (deterministic resampling indices via fixed arange shuffles)


def boot_ci(vals, idxmat):
    vals = np.asarray(vals, float)
    means = vals[idxmat].mean(axis=1)
    return 100 * vals.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def paired_ci(a, b, idxmat):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = (a - b)
    boot = d[idxmat].mean(axis=1)
    return 100 * d.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)


def main():
    path = sys.argv[1]
    recs = json.loads(open(path).read())
    # group by category
    bycat = defaultdict(list)
    for r in recs:
        bycat[r["category"]].append(r)
    cats = list(bycat) + ["OVERALL"]

    # deterministic bootstrap index matrices per n (seedless: use a fixed LCG)
    def idx_matrix(n):
        # simple reproducible PRNG (no Math.random/np seed dependence concerns)
        a, c, m = 1664525, 1013904223, 2**32
        x = 12345
        out = np.empty((B, n), dtype=np.int64)
        for i in range(B):
            for j in range(n):
                x = (a * x + c) % m
                out[i, j] = x % n
        return out

    print(f"dump: {path}")
    print(f"{'category':<32}{'n':>3}  " + "  ".join(f"{s:>22}" for s in SYS))
    for cat in cats:
        rs = recs if cat == "OVERALL" else bycat[cat]
        n = len(rs)
        im = idx_matrix(n)
        cells = []
        for s in SYS:
            vals = [r["systems"].get(s, {}).get("score", 0) for r in rs]
            m, lo, hi = boot_ci(vals, im)
            cells.append(f"{m:5.1f} [{lo:4.0f},{hi:4.0f}]")
        print(f"{cat:<32}{n:>3}  " + "  ".join(f"{c:>22}" for c in cells))

    print("\n=== Paired contrasts (95% CI of the difference; excludes 0 ⇒ significant) ===")
    for label, (A, Bn) in [("ours-routed − ours-flat", ("ours-routed", "ours-flat")),
                           ("ours-routed − Baseline", ("ours-routed", "Baseline")),
                           ("ours-routed − GraphRAG", ("ours-routed", "GraphRAG"))]:
        print(f"\n{label}:")
        for cat in cats:
            rs = recs if cat == "OVERALL" else bycat[cat]
            n = len(rs); im = idx_matrix(n)
            a = [r["systems"].get(A, {}).get("score", 0) for r in rs]
            b = [r["systems"].get(Bn, {}).get("score", 0) for r in rs]
            d, lo, hi = paired_ci(a, b, im)
            sig = "  *SIGNIFICANT*" if (lo > 0 or hi < 0) else ""
            print(f"  {cat:<32} Δ={d:+5.1f}  CI[{lo:+5.1f},{hi:+5.1f}]{sig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
