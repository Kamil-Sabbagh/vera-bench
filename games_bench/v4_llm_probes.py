#!/usr/bin/env python3
"""LLM probes that need real model calls — A2/A3/A4/A5 in ONE results table.

For every deterministically-scorable question we record, per model, two conditions:
  long_context  : the WHOLE rulebook (all editions + amendments) → answer   [the real task]
  partial_input : the QUESTION ONLY, no rulebook → answer                    [shortcut test]
plus a small REAL-GAME closed-book set (questions about Monopoly/Chess/etc).

From this one table we derive:
  A2  partial-input ≈ chance  → no annotation-artifact / hypothesis-only shortcut
  A3  real-game closed-book ≫ invented-game closed-book → corpus is contamination-free
      (models recall REAL game rules from pretraining but cannot answer our invented ones)
  A4  long-context accuracy vs difficulty (#amendments to target, #reference hops) → monotone
  A5  multi-model leaderboard + per-item discrimination → benchmark separates real systems

Models read keys internally (no .env exposure). Qwen via the localhost:4000 tunnel.
Run: python -m games_bench.v4_llm_probes [--models qwen_8b,deepseek-chat] [--limit N]
Writes games_bench/data/v4_llm_probes.json (incrementally).
"""
from __future__ import annotations
import sys, json, time, collections
from pathlib import Path

from games_bench.v4_games import GAMES, _corpus, derive_gold
from games_bench.v4_det_score import det_ok
from games_bench.v4_leaderboard import _game_corpus_text

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
SCORABLE = {"as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref", "temporal_multi_hop"}

ANSWER_SYS = ("You answer questions about a board game's rules. Answer concisely with the rule "
              "or value asked for. If the rule was removed/repealed, say so. If you do not know, "
              "give your best single concise answer anyway.")

# ── REAL-GAME closed-book set (A3): widely-known games; gold = acceptable substrings ──
REAL_GAME_QS = [
    ("In Monopoly, how much money does each player collect when they pass or land on GO?", ["200"]),
    ("In Monopoly, how many railroads are there on the standard board?", ["four", "4"]),
    ("In standard chess, how many squares can a king move in one turn?", ["one", "1"]),
    ("In chess, what is the only piece that can jump over other pieces?", ["knight"]),
    ("In Scrabble, how many letter tiles does each player draw to start?", ["seven", "7"]),
    ("In Catan (Settlers of Catan), what number on the dice triggers the robber?", ["seven", "7"]),
    ("In UNO, how many cards is each player dealt at the start?", ["seven", "7"]),
    ("In Risk, what is the maximum number of dice an attacker may roll in one attack?", ["three", "3"]),
    ("In Texas Hold'em poker, how many hole cards is each player dealt?", ["two", "2"]),
    ("In standard backgammon, how many checkers does each player have?", ["fifteen", "15"]),
    ("In Clue (Cluedo), what are the three categories of cards you must identify?", ["suspect", "weapon", "room"]),
    ("In Yahtzee, how many dice do you roll?", ["five", "5"]),
    ("In a standard game of bingo, how many numbers are on a column under the letter B (1-?)", ["15", "fifteen"]),
    ("In Connect Four, how many of your discs in a row do you need to win?", ["four", "4"]),
    ("In dominoes (double-six set), what is the highest number of pips on one end of a tile?", ["six", "6"]),
    ("In standard Go, what is the size of the full board (lines by lines)?", ["19"]),
]


# ── unified model dispatch (clients read their own keys; Qwen via tunnel) ────
_CLIENTS = {}


def _get_openai_like(which):
    if which in _CLIENTS:
        return _CLIENTS[which]
    if which == "gpt-4o-mini":
        from games_bench.v4_leaderboard import _client
        cli, mdl = _client()
        _CLIENTS[which] = (cli, mdl)
    elif which == "deepseek-chat":
        from games_bench.v3_rag import _judge_client
        cli, mdl, nm = _judge_client()
        if nm != "deepseek":
            raise RuntimeError("DeepSeek key unavailable")
        _CLIENTS[which] = (cli, mdl)
    return _CLIENTS[which]


def ask(model: str, system: str, prompt: str) -> str:
    try:
        if model.startswith("qwen"):
            from src.llm_client import call_llm
            return (call_llm(prompt, system_prompt=system, max_tokens=200, temperature=0.0,
                             enable_thinking=False, model_key=model) or "").strip()
        cli, mdl = _get_openai_like(model)
        r = cli.chat.completions.create(
            model=mdl, max_tokens=200, temperature=0.0, timeout=90,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        return (r.choices[0].message.content or "").strip()
    except Exception as e:
        return f"(err {e})"


# ── difficulty tags (deterministic, from the corpus structure) ───────────────
def difficulty_tags(game, q):
    tgt = q.get("target")
    n_amend = sum(1 for am in game["amendments"]
                  for op, lab in [(ch[0], (ch[1][0] if ch[0] == "INSERT" else ch[1])) for ch in am["changes"]]
                  if lab == tgt)
    hops = {"as_of_multi": 0, "change_multi": 0, "cross_ref": 1,
            "temporal_cross_ref": 1, "temporal_multi_hop": 2}.get(q["category"], 0)
    return n_amend, hops


def real_ok(ans, accept):
    a = (ans or "").lower()
    return any(s.lower() in a for s in accept)


def run(models, limit):
    out_path = DATA / "v4_llm_probes.json"
    results = []   # per (model, condition, item)
    # build the scorable question list once
    items = []
    for game in GAMES:
        corpus = _corpus(game)
        ctext = _game_corpus_text(game, corpus)
        for q in game["questions"]:
            if q["category"] not in SCORABLE:
                continue
            try:
                _v, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            n_amend, hops = difficulty_tags(game, q)
            items.append({"game": game["id"], "category": q["category"], "query": q["query"],
                          "gold": gold, "ctext": ctext, "n_amend": n_amend, "hops": hops})
    if limit:
        items = items[:limit]
    print(f"{len(items)} scorable items × {len(models)} models × 2 conditions "
          f"+ {len(REAL_GAME_QS)} real-game Qs/model", flush=True)

    for model in models:
        t0 = time.time()
        # main two conditions on the invented benchmark
        for cond in ("long_context", "partial_input"):
            ok = collections.defaultdict(lambda: [0, 0])
            for it in items:
                if cond == "long_context":
                    prompt = f"{it['ctext']}\n\nQuestion: {it['query']}\nAnswer:"
                else:
                    prompt = f"Question: {it['query']}\nAnswer:"
                ans = ask(model, ANSWER_SYS, prompt)
                good = bool(det_ok(ans, it["gold"], it["category"]))
                ok[it["category"]][0] += 1; ok[it["category"]][1] += int(good)
                results.append({"model": model, "cond": cond, "game": it["game"],
                                "category": it["category"], "n_amend": it["n_amend"],
                                "hops": it["hops"], "correct": good, "answer": ans[:80]})
            tot = [sum(v[0] for v in ok.values()), sum(v[1] for v in ok.values())]
            print(f"  [{model}] {cond:<14} {tot[1]}/{tot[0]} "
                  f"({100*tot[1]//max(tot[0],1)}%)  ({time.time()-t0:.0f}s)", flush=True)
            out_path.write_text(json.dumps({"models": models, "results": results,
                                            "real_game": []}, indent=2, ensure_ascii=False))
        # real-game closed-book (A3 contrast)
        rg = [0, 0]
        for q, accept in REAL_GAME_QS:
            ans = ask(model, ANSWER_SYS, f"Question: {q}\nAnswer:")
            good = real_ok(ans, accept)
            rg[0] += 1; rg[1] += int(good)
            results.append({"model": model, "cond": "real_closedbook", "game": "REAL",
                            "category": "real", "n_amend": 0, "hops": 0,
                            "correct": good, "answer": ans[:80], "query": q})
        print(f"  [{model}] real_closedbook {rg[1]}/{rg[0]} ({100*rg[1]//max(rg[0],1)}%)", flush=True)
        out_path.write_text(json.dumps({"models": models, "results": results}, indent=2, ensure_ascii=False))

    print(f"\nwrote {out_path}  ({len(results)} rows)")
    return 0


if __name__ == "__main__":
    models = ["qwen_8b", "deepseek-chat"]
    limit = 0
    if "--models" in sys.argv:
        models = sys.argv[sys.argv.index("--models") + 1].split(",")
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    raise SystemExit(run(models, limit))
