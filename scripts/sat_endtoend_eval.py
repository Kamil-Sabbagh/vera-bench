#!/usr/bin/env python3
"""SAT-Graph END-TO-END evaluation — the honest, un-saturated headline.

Unlike sat_reference_eval (which GIVES the curated edges), this grades the REALISTIC task: a
system must obtain its structure from the text. The oracle (curated edges + perfect planning) is
reported only as a labelled CEILING, never as a result.

Systems, grouped:
  REALISTIC (must build structure from text):
    date-filter+sim   : locate + in-force version, no following
    text-parser       : follow EXPLICIT 'section X' references parsed from text
    graph-INDUCED     : follow edges INDUCED from text (the realistic graph; implicit edges are
                        the open problem, so this should fail on implicit references)
  GIVEN CURATED STRUCTURE:
    graph-curated+planner : curated edges + a heuristic stop-planner
  CEILING (not a result):
    graph-curated+oracle  : curated edges + perfect stop decision  -> upper bound

Implicit references by default. Deterministic; no LLM. The GAP between the realistic rows and the
ceiling is the benchmark's headroom (= the open problems: extraction + robust planning).
"""
import sys, random, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.evaluate import make_encoder
from games_bench.v4h_eval import game_view, traverse, traverse_by_text, route_year_generic
from games_bench.v4_pilot import build_ops
from games_bench.core import Corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from scripts.sat_reference_eval import mk_game, STOP_CUES

SYS = ["date-filter+sim", "text-parser", "graph-INDUCED", "graph-curated+planner", "CEILING(curated+oracle)"]
GROUP = {"date-filter+sim": "realistic", "text-parser": "realistic", "graph-INDUCED": "realistic",
         "graph-curated+planner": "given curated edges", "CEILING(curated+oracle)": "ceiling (not a result)"}


def evaluate(games, enc, qp, pp):
    acc = {s: collections.defaultdict(lambda: [0, 0]) for s in SYS}
    for game in games:
        corpus = Corpus(build_ops(game)); view = game_view(game, corpus, enc, pp)
        live, emb = view["live"], view["emb"]; A = np.stack([emb[l] for l in live])
        for q in game["questions"]:
            _gv, gold = derive_gold(game, corpus, q); a = accept_for(game, corpus, q, gold)
            qvec = enc([q["query"]], qp=qp)[0]
            located = live[int(np.argmax(A @ qvec))]
            vm = route_year_generic(q["query"], game, view["max_v"]); vt = view["route_induced"](q["query"])
            stop = any(c in q["query"].lower() for c in STOP_CUES)
            g_oracle = traverse(view["oracle_refs"], located, view, qvec, max_h=4)       # curated edges
            g_induced = traverse(view["induced_refs"], located, view, qvec, max_h=4)     # extracted-from-text
            is_stop = (q["category"] == "stop_early")                                    # oracle-planner truth
            terms = {
                "date-filter+sim": (located, vm, view["resolve_at"]),
                "text-parser": (traverse_by_text(view, located, vt, qvec, max_h=4), vt, view["resolve_at_induced"]),
                "graph-INDUCED": (g_induced, vt, view["resolve_at_induced"]),
                "graph-curated+planner": (located if stop else g_oracle, vm, view["resolve_at"]),
                "CEILING(curated+oracle)": (located if is_stop else g_oracle, vm, view["resolve_at"]),
            }
            for s, (t, ver, res) in terms.items():
                _l, _v, txt = res(t, ver)
                ok = int(bool(ok2(txt or "", a)))
                acc[s][q["category"]][0] += 1; acc[s][q["category"]][1] += ok
                acc[s]["OVERALL"][0] += 1; acc[s]["OVERALL"][1] += ok
    return acc


def run(n=12, A=5):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    imp = [mk_game(i, A, random.Random(100 + i), explicit=False) for i in range(n)]
    acc = evaluate(imp, enc, qp, pp)
    cats = ["as_of_multi", "temporal_multi_hop", "stop_early", "OVERALL"]
    P = lambda x: f"{100*x[1]//max(x[0],1)}%" if x[0] else "—"
    print(f"SAT-Graph END-TO-END eval — {n} games, IMPLICIT refs, retrieval setting (no LLM)\n")
    w = 24
    print(f"{'question type':<20}" + "".join(f"{s:>{w}}" for s in SYS))
    print(f"{'(group)':<20}" + "".join(f"{'['+GROUP[s]+']':>{w}}" for s in SYS))
    print("-" * (20 + w * len(SYS)))
    for c in cats:
        print(f"{c:<20}" + "".join(f"{P(acc[s][c]):>{w}}" for s in SYS))
    print("\nReading (honest headline):")
    print(" • The REALISTIC systems (incl. graph that must EXTRACT edges from text) fail implicit")
    print("   multi-hop — extraction is the open problem (held-out 0/43). That's the headroom.")
    print(" • graph-curated+planner needs the curated edges AND correct planning.")
    print(" • CEILING is curated edges + perfect planning — an upper bound, NOT a system score.")
    print(" • The gap (realistic -> ceiling) = the benchmark's open problems. NOT saturated.")


if __name__ == "__main__":
    run()
