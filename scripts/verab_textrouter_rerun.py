#!/usr/bin/env python3
"""Direction B with the TEXT-DERIVED router as PRIMARY (supervisor review MW3).

The generator-metadata router (route_year_generic) reads game['amendments']/['years'],
which TG-RAG never sees — an oracle. The text router resolves versions only from the
question text + the year->version table printed in the rendered edition headers
(verab_router_derivability.py). The two agree on 276/300 questions; this script
re-executes ONLY the 24 divergent questions for the fair-flat@5 and structured arms
at their text-routed versions (identical code path, reader, prompts, scorer as the
original run — answers for agreeing questions stay byte-identical), and writes

  games_bench/data/tgrag_verabench_full36_textrouter.json   (the new PRIMARY)

The oracle-router artifact remains as the labeled upper bound.
Run: .venv/bin/python scripts/verab_textrouter_rerun.py
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SRC = REPO / "games_bench" / "data" / "tgrag_verabench_full36_rescored.json"
DERIV = REPO / "games_bench" / "data" / "verab_router_derivability.json"
OUT = REPO / "games_bench" / "data" / "tgrag_verabench_full36_textrouter.json"

_tv = importlib.util.spec_from_file_location("tv", str(REPO / "scripts" / "tgrag_verabench.py"))
tv = importlib.util.module_from_spec(_tv); _tv.loader.exec_module(tv)

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import game_view
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.evaluate import make_encoder
from games_bench.v4h_probes import ask, is_error


def main():
    art = json.loads(SRC.read_text())
    dis = json.loads(DERIV.read_text())["disagreements"]
    games = {g["id"]: g for g in build_games(family="a") + build_games(family="b")}
    enc, (qp, pp) = make_encoder(tv.tr._EMB_NAME)
    by_gid = {}
    for d in dis:
        by_gid.setdefault(d["gid"], []).append(d)

    # index the artifact rows for splicing
    idx = {(r["system"], r["gid"], r["qid"]): i for i, r in enumerate(art["rows"])}
    replaced, dropped = 0, 0
    for gid, items in sorted(by_gid.items()):
        game = games[gid]; corpus = _corpus(game)
        view = game_view(game, corpus, enc, pp)
        live = view["live"]; emb = view["emb"]
        M = np.stack([emb[l] for l in live]) if live else None
        for d in items:
            qi, tv_v = d["qid"], d["text_v"]
            q = game["questions"][qi]
            _v, gold = derive_gold(game, corpus, q)
            accept = accept_for(game, corpus, q, gold)
            # fair-flat@5 at the TEXT-routed version
            qvec = enc([q["query"]], qp=qp)[0]
            ranked = [live[i] for i in np.argsort(-(M @ qvec))]
            ps = tv.sfr.passages(view, ranked[:tv.K], tv_v)
            fans = ask(tv.READER, tv.sfr.READER_SYS, tv.sfr.build_prompt(ps, q["query"]), max_tokens=80)
            key = ("fair-flat@5", gid, qi)
            if not is_error(fans) and key in idx:
                art["rows"][idx[key]] = tv.make_row("fair-flat@5", game, q, qi, tv_v, fans, bool(ok2(fans, accept)))
                replaced += 1
            elif key in idx:
                art["rows"][idx[key]]["hit"] = None; dropped += 1
            # structured at the TEXT-routed version (deterministic)
            tgt = q.get("target")
            sans = (tv.text_at(game, corpus, tgt, tv_v) or "") if tgt else ""
            skey = ("structured", gid, qi)
            if skey in idx:
                art["rows"][idx[skey]] = tv.make_row("structured", game, q, qi, tv_v, sans,
                                                     bool(ok2(sans, accept)) if tgt else False)
            print(f"  {gid} q{qi} ({d['cat']}): v {d['gold_v']}→{tv_v}  fair_hit={art['rows'][idx[key]]['hit']}", flush=True)

    art.setdefault("meta", {})["router"] = ("TEXT-DERIVED (question + rendered edition headers only; "
                                            "verab_router_derivability.py); generator-metadata router is the oracle bound")
    OUT.write_text(json.dumps(art))
    print(f"\nreplaced {replaced} fair rows ({dropped} dropped), wrote {OUT.name}")

    # summary: overall + per-category, game-cluster CI
    sys.path.insert(0, str(REPO / "scripts"))
    from rescore_verabench import cluster_ci
    rows = [r for r in art["rows"] if r.get("hit") is not None]
    for sname in ("fair-flat@5", "tgrag-graph", "structured"):
        rs = [r for r in rows if r["system"] == sname]
        print(f"  {sname:14s} {sum(r['hit'] for r in rs)}/{len(rs)} = {sum(r['hit'] for r in rs)/len(rs):.3f}")
    m, lo, hi = cluster_ci(rows, "fair-flat@5", "tgrag-graph")
    print(f"  tgrag − fair (TEXT router): {m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
