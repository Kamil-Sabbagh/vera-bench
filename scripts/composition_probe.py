#!/usr/bin/env python3
"""Compositional lever probe: is the difficulty in REASONING, not lookup?

The hop+amendment ladder showed full-dump gpt-4o solves clean version resolution even at
6 hops / 12 amendments. This probe asks a different question: the answer is an ARITHMETIC
COMBINATION of K independently-amended values, each resolved as of the asked date —
  award(as of Y) = value_A(as of Y) + value_B(as of Y) [+ value_C(as of Y)]
No single clause states the answer; a structured store computes it exactly, an LLM must
resolve each operand's in-force version AND add them, all from the in-context history.

Three solvers on the SAME items:
  * gpt-4o     — whole history in context, concise
  * structured — resolve each operand @Y from the log, then sum (deterministic; the
                 'graph/SQL computes it exactly' row of the analytic story)
  * date-blind — sum the LATEST versions (ignores the date)

Word-number values keep the audited value-accept paraphrase-tolerant (sums <= 16).
Run: python scripts/composition_probe.py [G]      (writes /tmp/composition_probe.json)
"""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4_score2 import derive_accept, ok2, NUM_WORDS
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error

WORD = {v: k for k, v in NUM_WORDS.items()}
LLM = "gpt-4o"
AWARDS = ["Grand Tally", "Champion's Purse", "Season Prize", "Festival Bounty", "Guild Reward"]
ITEMS = ["ember", "pan", "skein", "vial", "gear", "frond", "kite", "flask"]


def _gen_item(rng, K, A, vmax):
    """K operand clauses, each amended A times; award = sum of operands as of the date."""
    award = rng.choice(AWARDS)
    items = rng.sample(ITEMS, K)
    secs = [f"{2+i}.1" for i in range(K)]            # operand clauses 2.1, 3.1, ...
    n_ed = A + 1
    years = [rng.randint(1990, 2002)]
    for _ in range(n_ed - 1):
        years.append(years[-1] + rng.randint(3, 6))
    # per-operand value sequence over editions (consecutive-distinct)
    seqs = []
    for _ in range(K):
        s = [rng.randint(2, vmax)]
        while len(s) < n_ed:
            nv = rng.randint(2, vmax)
            if nv != s[-1]:
                s.append(nv)
        seqs.append(s)
    estar = rng.randint(1, A - 1) if A >= 2 else A    # a middle edition
    asked_year = years[estar] + 1
    gold_sum = sum(seq[estar] for seq in seqs)
    latest_sum = sum(seq[-1] for seq in seqs)         # what date-blind would get

    # render the full-history dump
    lines = [f"RULEBOOK: The {award} Code",
             "\n== Standing rule =="]
    formula = " plus ".join(f"the {items[i]} value in section {secs[i]}" for i in range(K))
    lines.append(f"1.1: The {award} awarded to the champion equals {formula}.")
    for e, y in enumerate(years):
        lines.append(f"\n== Edition of {y} (edition {e}) ==")
        for i in range(K):
            lines.append(f"{secs[i]}: Each {items[i]} is worth {WORD[seqs[i][e]]} points.")
    lines.append("\n== Amendments ==")
    j = 1
    for e in range(1, n_ed):
        for i in range(K):
            lines.append(f"Amendment No. {j} of {years[e]} (took effect edition {e}); revised {secs[i]}")
            j += 1
    dump = "\n".join(lines)

    q = (f"In the {award} Code, under the rules in force in {asked_year}, how many points is the "
         f"{award} worth in total?")
    others = [f"Each {items[i]} is worth {WORD[seqs[i][estar]]} points." for i in range(K)]
    acc = derive_accept(f"The {award} is worth {WORD[gold_sum]} points.", "as_of_multi", others)
    return {"dump": dump, "q": q, "gold_sum": gold_sum, "latest_sum": latest_sum, "acc": acc}


def solve_llm(it):
    ans = ask(LLM, ANSWER_SYS, f"{it['dump']}\n\nQuestion: {it['q']}\nAnswer with the number of points.\nAnswer:",
              max_tokens=60)
    return None if is_error(ans) else ans

def _word_points(n):
    return f"{WORD.get(n, n)} points"


def run(cells, G, seed=20260623):
    rng = random.Random(seed)
    # sanity: structured solver is exact, date-blind degrades (no API)
    d, db, n = 0, 0, 0
    for _ in range(150):
        it = _gen_item(random.Random(rng.random()), 2, 6, 8)
        n += 1
        d += int(bool(ok2(_word_points(it["gold_sum"]), it["acc"])))
        db += int(bool(ok2(_word_points(it["latest_sum"]), it["acc"])))
    print(f"[sanity] structured {d}/{n}  date-blind {db}/{n}\n")
    out = []
    print(f"{'cell':<14}{'K':>3}{'A':>4} | {'gpt-4o':>9}{'structured':>12}{'date-blind':>12}")
    print("-" * 58)
    for (name, K, A, vmax) in cells:
        ok = tot = err = 0; sok = dok = 0
        for _ in range(G):
            it = _gen_item(rng, K, A, vmax)
            sok += int(bool(ok2(_word_points(it["gold_sum"]), it["acc"])))
            dok += int(bool(ok2(_word_points(it["latest_sum"]), it["acc"])))
            ans = solve_llm(it)
            if ans is None:
                err += 1; continue
            tot += 1; ok += int(bool(ok2(ans, it["acc"])))
        out.append({"cell": name, "K": K, "A": A, "n": tot, "errors": err,
                    "llm": [tot, ok], "structured": [G, sok], "date_blind": [G, dok]})
        p = lambda a, b: f"{a}/{b} ({100*a//max(b,1)}%)"
        print(f"{name:<14}{K:>3}{A:>4} | {p(ok,tot):>9}{p(sok,G):>12}{p(dok,G):>12}"
              + (f"  [{err}err]" if err else ""), flush=True)
    res = {"model": LLM, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "G": G, "cells": out,
           "note": "award = sum of K independently-amended values resolved as of the asked date; "
                   "structured computes exactly, gpt-4o must resolve each version AND add."}
    Path("/tmp/composition_probe.json").write_text(json.dumps(res, indent=2))
    print("\nwrote /tmp/composition_probe.json")
    return res


if __name__ == "__main__":
    G = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    # (name, K operands, A amendments-each, max operand value) — sums kept <= 16
    cells = [("sum2 A2", 2, 2, 8), ("sum2 A4", 2, 4, 8), ("sum2 A6", 2, 6, 8), ("sum2 A8", 2, 8, 8),
             ("sum3 A4", 3, 4, 5), ("sum3 A8", 3, 8, 5)]
    print(f"COMPOSITION PROBE — {len(cells)} cells x {G} = {len(cells)*G} gpt-4o calls\n")
    run(cells, G)
