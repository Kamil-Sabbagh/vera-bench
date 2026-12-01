#!/usr/bin/env python3
"""HARD-TIER ladder evaluation — the paper's headline table.

For each difficulty tier (H hops x A amendments) run, on the SAME themed games:
  * the real reference systems  (date-blind / FAIR+ 1-hop / iter / induced / oracle),
    reusing v4h_eval.game_view + traverse with the traverse cap RAISED to cover the
    deepest chain (scoped here only; the existing v4h_eval keeps max_h=4);
  * gpt-4o long-context  (whole version history in the prompt — the 99% regime).
All scored by the audited containment metric v4_score2.ok2.

Expected shape: transitive structured systems (iter/induced/oracle) hold ~100%; FAIR+
(1-hop) and date-blind fail; gpt-4o degrades along the ladder. API errors are retried and
EXCLUDED from denominators (never scored wrong), as in v4_frontier32.

Run:  python -m games_bench.v4_hardtier_eval            # writes data/v4_hardtier_eval.json
      python -m games_bench.v4_hardtier_eval --no-llm   # structured systems only (no API)
"""
from __future__ import annotations
import json, sys, time, collections
from pathlib import Path
import numpy as np

from games_bench.evaluate import make_encoder
from games_bench.v4h_eval import game_view, traverse, traverse_by_text, route_year_generic, SYS
from games_bench.v4_games import derive_gold, _corpus
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4_leaderboard import _game_corpus_text
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error
from games_bench.v4_hardtier import build_hard_games, TIERS, MAX_HOPS, N_PER_TIER, SEED

DATA = Path(__file__).resolve().parent / "data"
ENCODER = "all-MiniLM-L6-v2"
LLM = "gpt-4o"
ROWS = ["dateblind", "fair", "iter", "induced", "oracle", "llm"]


def _structured(game, view, q, qvec, acc):
    live = view["live"]
    A = np.stack([view["emb"][l] for l in live])
    located = live[int(np.argmax(A @ qvec))]
    v_meta = route_year_generic(q["query"], game, view["max_v"])
    v_text = view["route_induced"](q["query"])
    term = {"dateblind": located,
            "fair": traverse(view["oracle_refs"], located, view, qvec, transitive=False),
            "iter": traverse_by_text(view, located, v_text, qvec, max_h=MAX_HOPS),
            "induced": traverse(view["induced_refs"], located, view, qvec, max_h=MAX_HOPS),
            "induced_agn": traverse(view["induced_agn_refs"], located, view, qvec, max_h=MAX_HOPS),
            "oracle": traverse(view["oracle_refs"], located, view, qvec, max_h=MAX_HOPS)}
    ver = {"dateblind": view["max_v"], "fair": v_meta, "oracle": v_meta,
           "iter": v_text, "induced": v_text, "induced_agn": v_text}
    resolver = {"iter": view["resolve_at_induced"], "induced": view["resolve_at_induced"],
                "induced_agn": view["resolve_at_induced"]}
    out = {}
    for s in SYS:
        _l, _v, t = resolver.get(s, view["resolve_at"])(term[s], ver[s])
        out[s] = bool(ok2(t or "", acc))
    return out, (located == game["_struct"]["entry"])


def run(use_llm=True, n=N_PER_TIER):
    enc, (qp, pp) = make_encoder(ENCODER)
    print(f"[encoder {ENCODER}] [max_h {MAX_HOPS}] [llm {LLM if use_llm else 'OFF'}]\n")
    tiers_out = []
    t0 = time.time()
    for (tier, H, A) in TIERS:
        games = build_hard_games(tier, H, A, n=n)
        agg = {r: [0, 0] for r in ROWS}
        llm_err = 0
        loc_ok = 0
        for game in games:
            corpus = _corpus(game)
            view = game_view(game, corpus, enc, pp)
            ctext = _game_corpus_text(game, corpus) if use_llm else None
            for q in game["questions"]:
                _gv, gold = derive_gold(game, corpus, q)
                acc = accept_for(game, corpus, q, gold)
                qvec = enc([q["query"]], qp=qp)[0]
                sres, le = _structured(game, view, q, qvec, acc)
                loc_ok += int(le)
                for s in ("dateblind", "fair", "iter", "induced", "oracle"):
                    agg[s][0] += 1
                    agg[s][1] += int(sres[s])
                if use_llm:
                    # format nudge in the LLM prompt only (NOT in q['query'] used for
                    # retrieval) — asks for the noun so a correct value isn't dropped on a
                    # bare number; does not help pick the right value.
                    prompt = f"{ctext}\n\nQuestion: {q['query']}\nAnswer with the number of points.\nAnswer:"
                    ans = ask(LLM, ANSWER_SYS, prompt, max_tokens=60)
                    if is_error(ans):
                        llm_err += 1
                    else:
                        agg["llm"][0] += 1
                        agg["llm"][1] += int(bool(ok2(ans, acc)))
        rec = {"tier": tier, "H": H, "A": A, "n": len(games), "located_entry": loc_ok,
               "llm_errors": llm_err, **{r: agg[r] for r in ROWS}}
        tiers_out.append(rec)
        def pc(x): return f"{x[1]}/{x[0]} ({100*x[1]//max(x[0],1)}%)"
        print(f"  {tier} H={H:>2} A={A:>2} | date-blind {pc(agg['dateblind']):>11}  fair {pc(agg['fair']):>11}  "
              f"iter {pc(agg['iter']):>11}  induced {pc(agg['induced']):>11}  oracle {pc(agg['oracle']):>11}"
              + (f"  | gpt-4o {pc(agg['llm']):>11}" + (f" [{llm_err}err]" if llm_err else "") if use_llm else ""),
              flush=True)

    out = {"model": LLM, "encoder": ENCODER, "max_h": MAX_HOPS, "seed": SEED,
           "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "scorer": "v4_score2.ok2 (audited containment)", "tiers": tiers_out,
           "note": "transitive structured systems (iter/induced/oracle) resolve the explicit "
                   "chain + version; FAIR+ is 1-hop (fails on depth); date-blind ignores the date; "
                   "gpt-4o sees the whole history in context. API errors excluded from denominators."}
    if use_llm:
        (DATA / "v4_hardtier_eval.json").write_text(json.dumps(out, indent=2))
        print(f"\nwrote {DATA/'v4_hardtier_eval.json'}  ({time.time()-t0:.0f}s)")
    return out


if __name__ == "__main__":
    run(use_llm="--no-llm" not in sys.argv,
        n=int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else N_PER_TIER)
