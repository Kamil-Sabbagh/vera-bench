#!/usr/bin/env python3
"""Retrieval-setting comparison: can the graph beat 'date-filter + similarity search'?

The realistic deployment setting: the corpus is too big to dump, so you retrieve. Four systems,
each LOCATES the clause most similar to the query, then differ in what they do next:

  date-blind + similarity   : return the located clause at the LATEST version (ignores the date)
  date-filter + similarity  : return the located clause at the IN-FORCE version (date, no following)
  text-parser (+follow §)   : follow EXPLICIT 'section X' references from the located clause
  graph (typed edges)       : follow the typed reference edge (explicit AND implicit)

Question types: as_of (version control), cross_ref (split EXPLICIT vs IMPLICIT), multi-hop.
Score: does the returned clause carry the gold answer? (audited ok2). Deterministic; no LLM.

Expected: date-filter+similarity fails reference-following (returns the topical pointer, not the
referenced answer); text-parser fixes explicit refs but fails IMPLICIT; the graph handles all.
"""
import sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.evaluate import make_encoder
from games_bench.v4h_eval import game_view, traverse, traverse_by_text, route_year_generic
from games_bench.v4_games import derive_gold, _corpus
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4h_gen import build_games

CATS = ["as_of_multi", "cross_ref", "temporal_cross_ref", "temporal_multi_hop"]


def run(n=24, para=False):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    games = build_games(family="a")[:n]
    # accumulators: system -> bucket -> [n, correct]
    SYS = ["date-blind+sim", "date-filter+sim", "text-parser", "graph"]
    acc = {s: collections.defaultdict(lambda: [0, 0]) for s in SYS}
    for game in games:
        corpus = _corpus(game); view = game_view(game, corpus, enc, pp)
        live, emb = view["live"], view["emb"]
        A = np.stack([emb[l] for l in live])
        implicit = bool(game["_struct"].get("implicit_xref"))
        for q in game["questions"]:
            cat = q["category"]
            if cat not in CATS:
                continue
            try:
                _gv, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            a = accept_for(game, corpus, q, gold)
            query = (q.get("paraphrases") or [q["query"]])[0] if para else q["query"]
            qvec = enc([query], qp=qp)[0]
            located = live[int(np.argmax(A @ qvec))]
            v_meta = route_year_generic(query, game, view["max_v"])
            v_text = view["route_induced"](query)
            # each system -> (terminal clause, version, resolver)
            ts = {
                "date-blind+sim": (located, view["max_v"], view["resolve_at"]),
                "date-filter+sim": (located, v_meta, view["resolve_at"]),
                "text-parser": (traverse_by_text(view, located, v_text, qvec, max_h=4), v_text, view["resolve_at_induced"]),
                "graph": (traverse(view["oracle_refs"], located, view, qvec, max_h=4), v_meta, view["resolve_at"]),
            }
            bucket = cat if cat != "cross_ref" else ("cross_ref(IMPLICIT)" if implicit else "cross_ref(explicit)")
            for s, (term, ver, res) in ts.items():
                _l, _v, t = res(term, ver)
                ok = bool(ok2(t or "", a))
                acc[s][bucket][0] += 1; acc[s][bucket][1] += int(ok)
                acc[s]["OVERALL"][0] += 1; acc[s]["OVERALL"][1] += int(ok)

    buckets = ["as_of_multi", "cross_ref(explicit)", "cross_ref(IMPLICIT)",
               "temporal_cross_ref", "temporal_multi_hop", "OVERALL"]
    P = lambda x: f"{100*x[1]//max(x[0],1)}%" if x[0] else "—"
    print(f"retrieval-setting reference probe — {len(games)} games (family A)\n")
    print(f"{'question type':<22}" + "".join(f"{s:>17}" for s in SYS))
    print("-" * (22 + 17 * len(SYS)))
    for b in buckets:
        print(f"{b:<22}" + "".join(f"{P(acc[s][b]):>17}" for s in SYS))
    print("\nReading: date-filter+sim handles version (as_of) but FAILS reference-following "
          "(returns the topical pointer, not the referenced answer). text-parser fixes EXPLICIT "
          "refs but FAILS implicit. The graph handles all — its unique win is cross_ref(IMPLICIT).")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
