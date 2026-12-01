#!/usr/bin/env python3
"""Repeat runs for LLM point estimates (reviewer fix: single-run numbers carried
comparative claims). 3 repetitions of the long-context condition per model on the
family-A generated set; gpt-4o on a stratified 60-item subsample (cost control,
stated). Reports mean ± range per model. Scorer v3.

Run: python -m games_bench.v4_repeats          (writes data/v4_repeats.json)
"""
from __future__ import annotations
import json, time, random
from pathlib import Path

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4_leaderboard import _game_corpus_text
from games_bench.v4h_probes import ask, ANSWER_SYS

DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"
REPS = 3


def main():
    games = build_games()
    items = []
    for game in games:
        corpus = _corpus(game)
        ctext = _game_corpus_text(game, corpus)
        for q in game["questions"]:
            _v, gold = derive_gold(game, corpus, q)
            items.append({"q": q["query"], "acc": accept_for(game, corpus, q, gold),
                          "ctext": ctext, "game": game["id"]})
    rng = random.Random(0)
    sub60 = rng.sample(items, 60)
    plans = [("qwen_8b", items, "full-194"), ("deepseek-chat", items, "full-194"),
             ("gpt-4o", sub60, "stratified-60")]
    out = {"reps": REPS, "results": {}, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for model, pool, scope in plans:
        accs = []
        for rep in range(REPS):
            k = 0
            for it in pool:
                a = ask(model, ANSWER_SYS, f"{it['ctext']}\n\nQuestion: {it['q']}\nAnswer:")
                k += int(bool(ok2(a, it["acc"])))
            accs.append(100.0 * k / len(pool))
            print(f"  [{model}] rep {rep+1}/{REPS}: {accs[-1]:.1f}%  ({scope})", flush=True)
            out["results"][model] = {"scope": scope, "reps_pct": accs,
                                     "mean": sum(accs) / len(accs),
                                     "range": [min(accs), max(accs)]}
            (DATA / "v4_repeats.json").write_text(json.dumps(out, indent=2))
    print("\nLONG-CONTEXT mean ± range (scorer v3):")
    for m, r in out["results"].items():
        print(f"  {m:<16} {r['mean']:.1f}%  [{r['range'][0]:.1f}, {r['range'][1]:.1f}]  ({r['scope']})")
    print(f"wrote {DATA / 'v4_repeats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
