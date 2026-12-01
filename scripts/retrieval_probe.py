#!/usr/bin/env python3
"""Retrieval-setting probe: where structure HONESTLY matters.

Full-dump frontier LLMs solve versioned QA (shown: version-depth, hops, composition all
stay ~100%). The benchmark's structure argument is really about RETRIEVAL: when you do NOT
hand the model the whole history but must FETCH the right version from a corpus, a
version-blind retriever cannot tell the A+1 near-identical versions of a clause apart, so
the in-force one is often missing from the top-k — and the answer is then unrecoverable.

Same lever (amendment depth A) on a single value clause; three retrieval policies feed the
SAME gpt-4o reader:
  * naive RAG (version-blind) : top-k by text similarity over ALL version-chunks
  * version-aware (structure) : keep only chunks in force on the asked date, then top-k
  * date-blind                : top-k over the LATEST edition's chunks only
Also reports the mechanism directly: recall@k of the in-force version chunk.

Word-number values keep the audited value-accept paraphrase-tolerant.
Run: python scripts/retrieval_probe.py [G]      (writes /tmp/retrieval_probe.json)
"""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import re
from games_bench.evaluate import make_encoder
from games_bench.v4_score2 import NUM_WORDS
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error

WORD = {v: k for k, v in NUM_WORDS.items()}


def _nums_in(s):
    """All integers named in a string, as digits OR number-words."""
    out = {int(m) for m in re.findall(r"\d+", s)}
    low = s.lower()
    for w, v in NUM_WORDS.items():
        if re.search(rf"\b{re.escape(w)}\b", low):
            out.add(v)
    return out


def _num_score(ans, gold, wrong):
    """Right points value present, and NO wrong (other-version / distractor) value — format
    (digit/word/with-or-without 'points') does not matter. Standalone-probe scorer; avoids the
    benchmark scorer's bare-number rejection which is unfair to terse retrieval answers."""
    nums = _nums_in(ans)
    return gold in nums and not (nums & set(wrong))
LLM = "gpt-4o"
TOPK = 5
ITEMS = ["ember", "pan", "skein", "vial", "gear", "frond", "kite", "flask"]


def _gen(rng, A, vmax=16):
    item = rng.choice(ITEMS)
    n_ed = A + 1
    years = [rng.randint(1990, 2002)]
    for _ in range(n_ed - 1):
        years.append(years[-1] + rng.randint(3, 6))
    seq = rng.sample(range(2, vmax + 1), n_ed)      # DISTINCT word-values -> unambiguous gold
    estar = rng.randint(1, A - 1)                    # a MIDDLE edition (A>=2 only)
    asked_year = years[estar] + 1
    gold = seq[estar]
    # version-chunks of the value clause (one per edition) + distractor clauses (static)
    chunks = []
    for e, y in enumerate(years):
        chunks.append({"label": "2.1", "e": e, "year": y,
                       "text": f"Each {item} is worth {WORD[seq[e]]} points."})
    dvals = []
    for j in range(4):
        di = ITEMS[(ITEMS.index(item) + 1 + j) % len(ITEMS)]
        dv = rng.randint(2, vmax)
        dvals.append(dv)
        chunks.append({"label": f"3.{j+1}", "e": None, "year": None,
                       "text": f"Each {di} is worth {WORD[dv]} points."})
    q = (f"Under the rules in force in {asked_year}, how many points is each {item} worth?")
    wrong = (set(seq) - {gold}) | set(dvals)        # every value that is NOT the in-force answer
    return {"chunks": chunks, "q": q, "gold": gold, "wrong": sorted(wrong), "estar": estar,
            "item": item, "max_e": n_ed - 1}


def _retrieve(it, enc, qp, pp, policy):
    chunks = it["chunks"]
    if policy == "version_aware":
        cand = [c for c in chunks if c["e"] in (it["estar"], None)]
    elif policy == "date_blind":
        cand = [c for c in chunks if c["e"] in (it["max_e"], None)]
    else:  # naive: all version-chunks
        cand = chunks
    M = enc([c["text"] for c in cand], qp=pp)
    qv = enc([it["q"]], qp=qp)[0]
    order = np.argsort(M @ qv)[::-1][:TOPK]
    return [cand[i] for i in order]


def _ask_from(it, retrieved):
    body = "\n".join(f"[§{c['label']}" + (f", as in force {c['year']}" if c['year'] else "") + f"] {c['text']}"
                     for c in retrieved)
    prompt = (f"Rule excerpts:\n{body}\n\nQuestion: {it['q']}\nAnswer with the number of points.\nAnswer:")
    ans = ask(LLM, ANSWER_SYS, prompt, max_tokens=40)
    return None if is_error(ans) else ans


def run(cells, G, seed=20260623):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    rng = random.Random(seed)
    out = []
    print(f"top-k={TOPK}\n{'A':>3} | {'naive RAG':>10}{'version-aware':>14}{'date-blind':>12} | {'naive recall@k':>15}")
    print("-" * 62)
    for A in cells:
        agg = {p: [0, 0] for p in ("naive", "version_aware", "date_blind")}
        rec_hit = rec_tot = 0
        err = 0
        for _ in range(G):
            it = _gen(rng, A)
            for policy in ("naive", "version_aware", "date_blind"):
                retr = _retrieve(it, enc, qp, pp, policy)
                if policy == "naive":
                    rec_tot += 1
                    rec_hit += int(any(c["e"] == it["estar"] for c in retr))
                ans = _ask_from(it, retr)
                if ans is None:
                    err += 1; continue
                agg[policy][0] += 1
                agg[policy][1] += int(_num_score(ans, it["gold"], it["wrong"]))
        out.append({"A": A, "n": G, "errors": err, "recall_naive": [rec_tot, rec_hit],
                    **{p: agg[p] for p in agg}})
        p = lambda a: f"{a[1]}/{a[0]} ({100*a[1]//max(a[0],1)}%)"
        print(f"{A:>3} | {p(agg['naive']):>10}{p(agg['version_aware']):>14}{p(agg['date_blind']):>12} | "
              f"{rec_hit}/{rec_tot} ({100*rec_hit//max(rec_tot,1)}%)", flush=True)
    res = {"model": LLM, "topk": TOPK, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "G": G, "cells": out,
           "note": "single value clause amended A times; naive RAG is version-blind over all "
                   "version-chunks, version-aware filters to the in-force date. recall@k = how "
                   "often naive retrieval even includes the in-force version."}
    Path("/tmp/retrieval_probe.json").write_text(json.dumps(res, indent=2))
    print("\nwrote /tmp/retrieval_probe.json")
    return res


if __name__ == "__main__":
    G = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    cells = [2, 4, 8, 14]      # amendment depth (deeper; A=1 dropped as degenerate)
    print(f"RETRIEVAL PROBE — {len(cells)} cells x {G} x 3 policies = {len(cells)*G*3} gpt-4o calls\n")
    run(cells, G)
