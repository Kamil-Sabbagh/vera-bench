#!/usr/bin/env python3
"""Headroom regime: does the benchmark retain discriminative power once difficulty is cranked?

Reviewer concern: on the standard settings, fair baselines sit at 90-100%, so the instrument has
little room to measure future 'structure helps' claims. We answer by exercising the generator's
parametric difficulty: EXACT AGGREGATION at scale. The records are GIVEN to the reader in context
(no retrieval bottleneck), so any failure is pure aggregation, not retrieval. A structured index is
exact by construction; the question is whether a frontier LLM reader stays at ceiling as the number
of aggregated records grows.

Two question types over N records ("Rule i: each <item> is worth <word-number> points."):
  SUM   : the total of all values.
  COUNT : how many rules list a value strictly greater than a threshold.
Vary N; measure the LLM reader's EXACT-match accuracy (and mean |error|). Structured = 100%.

Run: python scripts/sat_headroom.py [--model gpt-4o --trials 6]
Writes games_bench/data/sat_headroom.json
"""
from __future__ import annotations
import sys, re, json, argparse, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_probes import ask, is_error
from games_bench.v4_score2 import NUM_WORDS
WORD = {v: k for k, v in NUM_WORDS.items()}
REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "games_bench" / "data" / "sat_headroom.json"
ITEMS = ["ember", "pan", "skein", "folio", "frame", "vial", "gear", "frond", "kite", "cairn",
         "flask", "stem", "cask", "kiln", "loom", "quill", "tide", "cog", "drift", "gravel"]


def records(n, rng):
    vals = [rng.randint(2, 16) for _ in range(n)]
    lines = [f"Rule {i+1}: each {ITEMS[i % len(ITEMS)]}-{i+1} is worth {WORD[v]} points." for i, v in enumerate(vals)]
    return vals, "\n".join(lines)


def parse_int(s):
    s = (s or "").lower()
    for w, d in NUM_WORDS.items():
        s = re.sub(rf"\b{w}\b", str(d), s)
    nums = re.findall(r"-?\d+", s.replace(",", ""))
    return int(nums[-1]) if nums else None


def run(model="gpt-4o", trials=6, Ns=(5, 10, 20, 40, 80)):
    res = {"model": model, "trials": trials, "Ns": list(Ns), "sum": {}, "count": {}}
    for N in Ns:
        s_ok = s_err = c_ok = c_err = 0
        for t in range(trials):
            rng = random.Random(1000 * N + t)
            vals, body = records(N, rng)
            thr = 8
            gold_sum, gold_cnt = sum(vals), sum(1 for v in vals if v > thr)
            qs = (f"Below are {N} rules.\n\n{body}\n\nWhat is the EXACT total of all the point values "
                  f"listed above? Answer with just the number.")
            qc = (f"Below are {N} rules.\n\n{body}\n\nEXACTLY how many rules list a value strictly greater "
                  f"than {thr} points? Answer with just the number.")
            a = ask(model, "You compute exact arithmetic over the given records. Answer with only a number.", qs, max_tokens=40)
            b = ask(model, "You compute exact counts over the given records. Answer with only a number.", qc, max_tokens=40)
            if not is_error(a):
                p = parse_int(a); s_ok += int(p == gold_sum); s_err += abs((p if p is not None else 0) - gold_sum)
            if not is_error(b):
                p = parse_int(b); c_ok += int(p == gold_cnt); c_err += abs((p if p is not None else 0) - gold_cnt)
        res["sum"][N] = {"acc": round(100 * s_ok / trials), "mean_abs_err": round(s_err / trials, 1)}
        res["count"][N] = {"acc": round(100 * c_ok / trials), "mean_abs_err": round(c_err / trials, 2)}
        print(f"  N={N:<3} SUM acc={res['sum'][N]['acc']:>3}% (|err|={res['sum'][N]['mean_abs_err']})   "
              f"COUNT acc={res['count'][N]['acc']:>3}% (|err|={res['count'][N]['mean_abs_err']})   [structured=100%]")
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nReading: if the LLM reader's exact-match accuracy FALLS with N while the structured index "
          f"stays 100%,\nthe benchmark retains headroom on demand — a fair baseline is below ceiling.")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o"); ap.add_argument("--trials", type=int, default=6)
    a = ap.parse_args()
    run(a.model, a.trials)
