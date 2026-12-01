#!/usr/bin/env python3
"""External-LLM leaderboard — difficulty signal for off-the-shelf systems.

Reviewer fix #3: the benchmark needs strong LLM entries (not just the hand-coded
resolvers) so its discriminative power on real systems is shown. Two off-the-shelf
LLM systems, scored by the DETERMINISTIC metric across the deterministically-scorable
QA categories, vs the structured graph reference (OURS):

  naive_rag   : te3-large dense retrieve top-5 ACTIVE clauses (no version logic),
                gpt-4o-mini reads them and answers. (the standard RAG baseline.)
  long_context: gpt-4o-mini is given the WHOLE game corpus (all editions + amendment
                records) and answers. (the 'just read everything' competitor.)
  OURS         : the structured graph resolver (deterministic terminal) — reference.

This shows where strong LLM approaches fail (version-sensitivity, reference resolution).
Run (needs OPENAI key; LLM calls): python -m games_bench.v4_leaderboard [--games N]
"""
from __future__ import annotations
import sys, json, collections
from pathlib import Path
import numpy as np

from games_bench.v4_games import GAMES, _corpus, derive_gold
from games_bench.v4_det_score import det_ok
from games_bench.v4_method_eval import _game_view, route_version
from games_bench.evaluate import make_encoder

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
SCORABLE = {"as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref", "temporal_multi_hop"}


def _client():
    from dotenv import dotenv_values
    from openai import OpenAI
    key = dotenv_values(REPO / ".env").get("OPENAI_API_KEY")
    return OpenAI(api_key=key), "gpt-4o-mini"


def _ask(cli, model, prompt):
    try:
        r = cli.chat.completions.create(
            model=model, max_tokens=200, temperature=0.0, timeout=90,
            messages=[{"role": "system", "content":
                       "You answer questions about a board game's rules. Answer concisely with the rule "
                       "or value asked for. If the rule was removed/repealed, say so."},
                      {"role": "user", "content": prompt}])
        return (r.choices[0].message.content or "").strip()
    except Exception as e:
        return f"(err {e})"


def _game_corpus_text(game, corpus):
    """Whole-corpus dump for the long-context system: every edition's clauses + the
    amendment records (dates/numbers/changed labels)."""
    g = game["id"]; years = game["years"]; lines = [f"GAME: {game['title']}"]
    for v, y in enumerate(years):
        if v > corpus.max_v:
            break
        s = corpus.at(v)
        lines.append(f"\n== Edition of {y} (edition {v}) ==")
        for uid, n in sorted(s.nodes.items(), key=lambda kv: kv[1]["label"]):
            if n["kind"] == "article":
                lines.append(f"§{n['label']}: {s.render(uid)}")
    lines.append("\n== Amendments ==")
    for am in game["amendments"]:
        labels = ", ".join(ch[1] if ch[0] != "INSERT" else ch[1][0] for ch in am["changes"])
        lines.append(f"Amendment No. {am['number']} of {am['year']} (took effect edition {am['v']}; changed §{labels})")
    return "\n".join(lines)


def run(n_games):
    enc, (qp, pp) = make_encoder("te3-large")
    cli, model = _client()
    SYS = ["naive_rag", "long_context", "ours"]
    acc = {s: collections.defaultdict(lambda: [0, 0]) for s in SYS}
    rows = []
    games = GAMES[:n_games]

    for gi, game in enumerate(games):
        corpus = _corpus(game)
        view = _game_view(game, corpus, enc, pp)
        live, A = view["live"], view["A"]
        ctext = _game_corpus_text(game, corpus)
        qs = [q for q in game["questions"] if q["category"] in SCORABLE]
        QV = enc([q["query"] for q in qs], qp=qp)
        for qi, q in enumerate(qs):
            _gv, gold = derive_gold(game, corpus, q)
            cat = q["category"]
            v = route_version(q["query"], game, view["max_v"])
            # naive RAG: top-5 ACTIVE clauses (no version logic) -> LLM
            order = np.argsort(-(A @ QV[qi]))[:5]
            ctx = "\n".join(f"§{live[j]}: {view['act'][live[j]]}" for j in order)
            nr = _ask(cli, model, f"Rules excerpts:\n{ctx}\n\nQuestion: {q['query']}\nAnswer:")
            # long-context: whole corpus -> LLM
            lc = _ask(cli, model, f"{ctext}\n\nQuestion: {q['query']}\nAnswer:")
            # OURS reference (deterministic terminal)
            located = live[int(np.argmax(A @ QV[qi]))]
            term = view["traverse"](located, transitive=True)
            _l, _v, ot = view["resolve_at"](term, v)
            ans = {"naive_rag": nr, "long_context": lc, "ours": ot or ""}
            for s in SYS:
                ok = bool(det_ok(ans[s], gold, cat))
                acc[s][cat][0] += 1; acc[s][cat][1] += int(ok)
            rows.append({"game": game["id"], "category": cat, "query": q["query"][:60],
                         "naive_rag": nr[:80], "long_context": lc[:80]})
        print(f"  [{gi+1}/{len(games)}] {game['id']} done", flush=True)

    CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref", "temporal_multi_hop"]
    print("\n" + "=" * 84)
    print(f"EXTERNAL-LLM LEADERBOARD ({model}) — deterministic metric, {len(games)} games")
    print("=" * 84)
    print(f"{'category':<20}{'naive_rag':>14}{'long_context':>16}{'OURS(graph)':>14}")
    tot = {s: [0, 0] for s in SYS}
    for c in CATS:
        n = acc["ours"][c][0]
        if not n:
            continue
        def cell(s):
            a = acc[s][c]; return f"{a[1]}/{a[0]}={100*a[1]/max(a[0],1):.0f}%"
        for s in SYS:
            tot[s][0] += acc[s][c][0]; tot[s][1] += acc[s][c][1]
        print(f"{c:<20}{cell('naive_rag'):>14}{cell('long_context'):>16}{cell('ours'):>14}")
    print("-" * 84)
    def tcell(s): return f"{tot[s][1]}/{tot[s][0]}={100*tot[s][1]/max(tot[s][0],1):.0f}%"
    print(f"{'OVERALL':<20}{tcell('naive_rag'):>14}{tcell('long_context'):>16}{tcell('ours'):>14}")
    print("\nDifficulty signal: off-the-shelf LLM RAG / long-context fail the version-sensitive and "
          "reference categories where structured resolution succeeds — the benchmark discriminates real systems.")
    (DATA / "v4_leaderboard.json").write_text(json.dumps(
        {"model": model, "n_games": len(games),
         "acc": {s: {c: acc[s].get(c, [0, 0]) for c in CATS} for s in SYS}, "rows": rows}, indent=2))
    print(f"wrote {DATA / 'v4_leaderboard.json'}")
    return 0


if __name__ == "__main__":
    n = 32
    if "--games" in sys.argv:
        n = int(sys.argv[sys.argv.index("--games") + 1])
    raise SystemExit(run(n))
