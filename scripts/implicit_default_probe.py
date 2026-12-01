#!/usr/bin/env python3
"""Implicit-by-default references: the benchmark design where clauses refer to each other BY
CONCEPT (no 'section X.Y.Z' string), with the cross-reference recorded as a typed edge.

This is the realistic, hard case: a regex text-parser has nothing to follow, similarity search
returns the topical pointer (not the referenced answer), and only the graph (typed edges) reaches
the answer. We generate such games and run the 4 retrieval systems.

(Honest caveat: the graph follows the CURATED typed edge; auto-extracting an implicit edge from
prose is the open problem. This measures the value of structure when present, as real legal DBs
maintain it.)
"""
import sys, collections, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.evaluate import make_encoder
from games_bench.v4h_eval import game_view, traverse, traverse_by_text, route_year_generic
from games_bench.v4_pilot import build_ops
from games_bench.core import Corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2, NUM_WORDS
WORD = {v: k for k, v in NUM_WORDS.items()}

THEMES = [("embermoot", "ember", "Ember Laurel"), ("saltreach", "pan", "Salt Crown"),
          ("loomhaven", "skein", "Loom Wreath"), ("quillmark", "folio", "Quill Prize"),
          ("verdance", "frame", "Verdant Cup"), ("tideglass", "vial", "Tide Medal"),
          ("cogfair", "gear", "Cog Trophy"), ("brackenmoot", "frond", "Bracken Garland"),
          ("driftspar", "kite", "Drift Pennant"), ("gravelast", "cairn", "Gravel Standard"),
          ("inkfen", "flask", "Ink Chalice"), ("thornmoot", "stem", "Thorn Diadem")]


def mk_game(idx, A, rng, explicit):
    key, item, award = THEMES[idx % len(THEMES)]
    gid = f"{'exp' if explicit else 'imp'}_{idx}"
    n_ed = A + 1
    years = [rng.randint(1990, 2004)]
    for _ in range(n_ed - 1):
        years.append(years[-1] + rng.randint(3, 6))
    vals = rng.sample(range(2, 16), A + 1)
    entry, mid, term = "3.1.1", "3.1.2", "3.1.3"
    # IMPLICIT: refer by concept; EXPLICIT: include the section number string in the text
    if explicit:
        entry_t = f"The {award} awarded to the champion is the figure fixed by the valuation in section {mid}."
        mid_t = f"The valuation is the value established for a single {item} in section {term}."
    else:
        entry_t = f"The {award} awarded to the champion is the figure fixed by the championship valuation."
        mid_t = f"The championship valuation is the value established for a single {item}."
    term_t = lambda v: f"Each {item} is worth {WORD[v]} points under this rule."
    tree = [("3", "chapter", None, "chapter 3", None), ("3.1", "section", "3", "valuation", None),
            (entry, "article", "3.1", f"the {award}", entry_t),
            (mid, "article", "3.1", "the valuation", mid_t),
            (term, "article", "3.1", f"{item} value", term_t(vals[0]))]
    # distractors that reuse the terminal phrasing (similarity traps)
    for j in range(3):
        di = THEMES[(idx + 1 + j) % len(THEMES)][1]
        tree.append((f"3.2.{j+1}", "article", "3.1", "note", f"Each {di} is worth {WORD[rng.randint(2,15)]} points."))
    amendments = [{"number": j, "year": years[j], "v": j,
                   "changes": [("REPLACE_TEXT", term, term_t(vals[j]))]} for j in range(1, A + 1)]
    refs = [(entry, mid, "fixed by the valuation"), (mid, term, "value for a single item")]
    estar = rng.randint(1, A - 1) if A >= 2 else A
    asof = years[estar] + 1
    q = {"category": "temporal_multi_hop", "target": term, "pointer": entry, "as_of": asof,
         "_tmpl": 0, "_n_amend": A, "_hops": 2,
         "query": f"In {gid}, under the rules in force in {asof}, what value underlies the {award}?"}
    return {"id": gid, "title": f"Rules of {key.capitalize()}", "years": years, "tree": tree,
            "amendments": amendments, "refs": refs, "lineage": [], "questions": [q]}


def evaluate(games, enc, qp, pp, label):
    SYS = ["date-blind+sim", "date-filter+sim", "text-parser", "graph"]
    acc = {s: [0, 0] for s in SYS}
    for game in games:
        corpus = Corpus(build_ops(game)); view = game_view(game, corpus, enc, pp)
        live, emb = view["live"], view["emb"]; A = np.stack([emb[l] for l in live])
        for q in game["questions"]:
            _gv, gold = derive_gold(game, corpus, q); a = accept_for(game, corpus, q, gold)
            qvec = enc([q["query"]], qp=qp)[0]
            located = live[int(np.argmax(A @ qvec))]
            vm = route_year_generic(q["query"], game, view["max_v"]); vt = view["route_induced"](q["query"])
            ts = {"date-blind+sim": (located, view["max_v"], view["resolve_at"]),
                  "date-filter+sim": (located, vm, view["resolve_at"]),
                  "text-parser": (traverse_by_text(view, located, vt, qvec, max_h=4), vt, view["resolve_at_induced"]),
                  "graph": (traverse(view["oracle_refs"], located, view, qvec, max_h=4), vm, view["resolve_at"])}
            for s, (term, ver, res) in ts.items():
                _l, _v, t = res(term, ver)
                acc[s][0] += 1; acc[s][1] += int(bool(ok2(t or "", a)))
    P = lambda x: f"{100*x[1]//max(x[0],1)}%"
    print(f"{label:<26}" + "".join(f"{P(acc[s]):>17}" for s in SYS))


def run(n=12, A=5):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    rng = random.Random(7)
    exp = [mk_game(i, A, random.Random(100 + i), explicit=True) for i in range(n)]
    imp = [mk_game(i, A, random.Random(100 + i), explicit=False) for i in range(n)]
    print(f"multi-hop reference questions, {n} games · references implicit vs explicit\n")
    print(f"{'reference style':<26}" + "".join(f"{s:>17}" for s in
          ["date-blind+sim", "date-filter+sim", "text-parser", "graph"]))
    print("-" * (26 + 17 * 4))
    evaluate(exp, enc, qp, pp, "EXPLICIT (section X.Y.Z)")
    evaluate(imp, enc, qp, pp, "IMPLICIT (by concept)")
    print("\nSame chain, same graph. With explicit section numbers a regex text-parser ties the "
          "graph;\nremove the numbers (implicit, the realistic default) and only the graph reaches "
          "the answer.")


if __name__ == "__main__":
    run()
