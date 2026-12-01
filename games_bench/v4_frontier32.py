#!/usr/bin/env python3
"""Frontier-model run on the 32-game CONTROLLED set (reviewer fix: the hard set's
difficulty was only measured for mini-class models) + the frontier partial-input
control on the heterogeneous set (matched guessing floor).

  gpt-4o long-context on all 338 questions of the 32-game set (whole-corpus prompt),
  scored with scorer v2;  gpt-4o question-only on the 194 v4h questions.

Run: python -m games_bench.v4_frontier32     (writes data/v4_frontier32.json)
"""
from __future__ import annotations
import json, time, collections
from pathlib import Path

from games_bench.v4_games import GAMES, _corpus, derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4_leaderboard import _game_corpus_text
from games_bench.v4h_gen import build_games, _corpus as _hcorpus
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error

DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"
MODEL = "gpt-4o"


def main():
    acc = collections.defaultdict(lambda: [0, 0])
    errs = collections.defaultdict(int)
    rows = []
    t0 = time.time()
    for gi, game in enumerate(GAMES):
        corpus = _corpus(game)
        ctext = _game_corpus_text(game, corpus)
        for q in game["questions"]:
            _v, gold = derive_gold(game, corpus, q)
            a = accept_for(game, corpus, q, gold)
            ans = ask(MODEL, ANSWER_SYS, f"{ctext}\n\nQuestion: {q['query']}\nAnswer:")
            if is_error(ans):
                errs[q["category"]] += 1          # EXCLUDED from denominators, never False
                continue
            good = bool(ok2(ans, a))
            acc[q["category"]][0] += 1; acc[q["category"]][1] += int(good)
            rows.append({"game": game["id"], "category": q["category"], "correct": good,
                         "answer": ans[:90]})
        print(f"  [{gi+1}/32] {game['id']} done", flush=True)

    pi = [0, 0]
    for game in build_games():
        corpus = _hcorpus(game)
        for q in game["questions"]:
            _v, gold = derive_gold(game, corpus, q)
            a = accept_for(game, corpus, q, gold)
            ans = ask(MODEL, ANSWER_SYS, f"Question: {q['query']}\nAnswer:")
            pi[0] += 1; pi[1] += int(bool(ok2(ans, a)))
    print(f"  v4h partial-input ({MODEL}): {pi[1]}/{pi[0]}", flush=True)

    print("\n" + "=" * 70)
    print(f"FRONTIER ({MODEL}) on the 32-game CONTROLLED set — long-context, scorer v2")
    print("=" * 70)
    tot = [0, 0]
    for c, (n, k) in sorted(acc.items()):
        tot[0] += n; tot[1] += k
        print(f"  {c:<22}{k}/{n}  ({100*k/max(n,1):.0f}%)")
    print(f"  {'OVERALL':<22}{tot[1]}/{tot[0]}  ({100*tot[1]/max(tot[0],1):.0f}%)")
    print(f"  v4h question-only (guessing floor): {pi[1]}/{pi[0]} ({100*pi[1]/max(pi[0],1):.0f}%)")
    out = {"model": MODEL, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "acc_32g": {c: v for c, v in acc.items()},
           "acc_32g_clean": {c: {"n_scored": v[0], "correct": v[1], "n_errors": errs.get(c, 0)}
                             for c, v in acc.items()},
           "errors_total": sum(errs.values()), "overall_32g": tot,
           "v4h_partial_input": pi, "rows": rows,
           "instrumentation_note": "API-error responses are retried with backoff and, if "
                                   "persistent, EXCLUDED from denominators (n_errors), never "
                                   "scored as wrong; released rows contain no error strings."}
    (DATA / "v4_frontier32.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {DATA / 'v4_frontier32.json'}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
