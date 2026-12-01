#!/usr/bin/env python3
"""Fair AGENTIC baseline on the 3 extra VERA categories (relative_date, reenact_*).

Motivation (user + reviewer finding): fair-flat's year-router scores 0.00 on relative_date — that is a
broken-baseline artifact (the router needs an explicit year; relative-time questions carry none), not
evidence that non-graph retrieval can't do relative time. The fair comparison is an agent that can
resolve the event first, then fetch the right edition: the repo's existing self-ask loop
(games_bench.v4h_probes.agentic_answer — up to 3 dense searches over version-labeled chunks, then a
forced answer), run with deepseek-chat, scored with the SAME deterministic scorer as Direction B.

Writes games_bench/data/verab_agentic_extras.json.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_probes import agentic_answer, game_chunks
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.evaluate import make_encoder

CATS = ["relative_date", "reenact_current", "reenact_history"]
MODEL = "deepseek-chat"
OUT = REPO / "games_bench" / "data" / "verab_agentic_extras.json"


def main():
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")   # canonical encoder, same family as fair-flat
    games = build_games(family="a") + build_games(n=12, family="b")
    rows, t0 = [], time.time()
    for gi, game in enumerate(games, 1):
        corpus = _corpus(game)
        qs = [(qi, q) for qi, q in enumerate(game["questions"]) if q["category"] in CATS]
        if not qs:
            continue
        chunks = game_chunks(game, corpus)
        CV = enc([f"[§{l}] {t}" for l, _y, t in chunks], qp=pp)
        for qi, q in qs:
            _v, gold = derive_gold(game, corpus, q)
            acc = accept_for(game, corpus, q, gold)
            ans, searches = agentic_answer(MODEL, game, q["query"], chunks, CV, enc, qp)
            hit = bool(ok2(ans, acc))
            rows.append({"system": "agentic-flat", "gid": game["id"], "cat": q["category"], "qid": qi,
                         "query": q["query"], "hit": int(hit), "searches": searches, "answer": str(ans)[:300]})
        done = sum(r["hit"] for r in rows)
        print(f"[{gi}/36] {game['id']}: cumulative {done}/{len(rows)}", flush=True)
        OUT.write_text(json.dumps({"model": MODEL, "encoder": "all-MiniLM-L6-v2",
                                   "agent": "self-ask <=3 searches (v4h_probes.agentic_answer)",
                                   "rows": rows}, indent=2))
    print(f"\n=== agentic-flat on the extra categories ({time.time()-t0:.0f}s) ===")
    for c in CATS:
        sub = [r for r in rows if r["cat"] == c]
        if sub:
            print(f"  {c:18s} {np.mean([r['hit'] for r in sub]):.2f}  (n={len(sub)},"
                  f" avg searches {np.mean([r['searches'] for r in sub]):.1f})")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    raise SystemExit(main())
