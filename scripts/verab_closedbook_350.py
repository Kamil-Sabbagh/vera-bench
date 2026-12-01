#!/usr/bin/env python3
"""Definitive closed-book floor on the FULL 36-game / 350-question release (supervisor
review, verified-claims mismatch: the paper's '0/274' came from an older partial-input
experiment; the matched-difficulty probe is 0/24 per model). This run asks the reader
every release question with NO corpus context and scores with the FIXED audited scorer.

Writes games_bench/data/verab_closedbook_350.json.
Run: .venv/bin/python scripts/verab_closedbook_350.py [--model deepseek-chat]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4h_probes import ask, is_error

SYS = ("Answer the question from your own knowledge. Reply with a single short phrase "
       "or sentence — no explanations. If you do not know, say 'unknown'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-chat")
    a = ap.parse_args()
    games = build_games(family="a") + build_games(family="b")
    rows, hits, n, errs = [], 0, 0, 0
    for game in games:
        corpus = _corpus(game)
        for qi, q in enumerate(game["questions"]):
            try:
                _v, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            accept = accept_for(game, corpus, q, gold)
            ans = ask(a.model, SYS, f"Question: {q['query']}\nAnswer:", max_tokens=60)
            if is_error(ans):
                errs += 1
                rows.append({"gid": game["id"], "qid": qi, "cat": q["category"], "hit": None, "answer": str(ans)[:120]})
                continue
            hit = bool(ok2(ans, accept))
            hits += int(hit); n += 1
            rows.append({"gid": game["id"], "qid": qi, "cat": q["category"], "hit": int(hit), "answer": ans})
        print(f"{game['id']}: cumulative {hits}/{n} ({errs} errors)", flush=True)
    out = {"model": a.model, "scorer": "v4_score2.ok2 (value-span fix)", "n": n, "hits": hits,
           "errors": errs, "rows": rows,
           "note": "closed-book floor on the full 36-game/350-question release; no context given"}
    (REPO / "games_bench" / "data" / "verab_closedbook_350.json").write_text(json.dumps(out))
    print(f"\nCLOSED-BOOK FLOOR: {hits}/{n} ({errs} errors) -> verab_closedbook_350.json")


if __name__ == "__main__":
    main()
