#!/usr/bin/env python3
"""Strong-LLM probe on the stop_early / relative_date categories (the artifact
v4_newcats_llm.json's producing script — round-7 reviewer fix: load-bearing
artifacts must have committed runners with provenance).
Run: python -m games_bench.v4_newcats_llm"""
import json, time, collections
from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4_leaderboard import _game_corpus_text
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error
from pathlib import Path

def main(model="deepseek-chat"):
    acc = collections.defaultdict(lambda: [0, 0]); err = 0; rows = []
    for game in build_games():
        corpus = _corpus(game); ctext = _game_corpus_text(game, corpus)
        for q in game["questions"]:
            if q["category"] not in ("stop_early", "relative_date"):
                continue
            _v, gold = derive_gold(game, corpus, q)
            a = accept_for(game, corpus, q, gold)
            ans = ask(model, ANSWER_SYS, f"{ctext}\n\nQuestion: {q['query']}\nAnswer:")
            if is_error(ans):
                err += 1; continue
            good = bool(ok2(ans, a))
            acc[q["category"]][0] += 1; acc[q["category"]][1] += int(good)
            rows.append({"game": game["id"], "category": q["category"], "correct": good,
                         "answer": ans[:90]})
    out = {"provenance": {"model": model, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "scorer": "v4_score2 v3.3"},
           "acc": {c: v for c, v in acc.items()}, "n_errors": err, "rows": rows}
    Path("games_bench/data/v4_newcats_llm.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print({c: f"{v[1]}/{v[0]}" for c, v in acc.items()}, "errors:", err)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
