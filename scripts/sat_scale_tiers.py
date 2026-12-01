#!/usr/bin/env python3
"""Scale tiers + EFFECTIVE CORPUS SIZE — the direct answer to "a bigger context window
trivially wins because the corpus is small" (paper §7.1; design in docs/LEADERBOARD_DESIGN.md).

We turn corpus size into the measured x-axis. A `tier` is a target corpus size in tokens; a corpus
at that size is one FOCUS game (which owns the asked question + deterministic gold) padded with
same-schema DISTRACTOR games drawn from OTHER seeds (plausible, lexically-distinct rulebooks — a
hard needle, not junk). We then report, per tier:

  systems (differ only in how much of the corpus they must consume):
    structured   : exact version-resolved selection of the target clause. Corpus-INVARIANT by
                   construction (no similarity over the pool) -> flat line; 0 query-time LLM tokens.
    flat@k       : global cosine top-k over EVERY clause in the pooled corpus, version-resolved.
                   Small fixed budget -> ~scale-robust; ~k passages of query-time context.
    full-context : (accuracy needs an LLM reader, --reader) the WHOLE corpus in the prompt. Its
                   query-time COST is the corpus token size itself -> grows S->XL, then LOCKED OUT
                   when the corpus exceeds the window. Cost is measured deterministically here;
                   accuracy is filled in by the gated (expensive) reader run.

  metrics:
    L1 recall-in-context (deterministic, no LLM) per system per tier;
    query-time input tokens per system per tier (the cost axis, §7.3);
    EFFECTIVE CORPUS SIZE  ECS(system; tau) = largest tier token-size at which recall >= tau
      (default tau=0.5). structured -> unbounded (within tested tiers); full-context -> finite.

Run (DETERMINISTIC core, no LLM — flat@k recall + structured + cost curves for all systems):
    python scripts/sat_scale_tiers.py --tiers S,M
    python scripts/sat_scale_tiers.py --tiers S,M,L            # L ~900K tokens, slower (more embedding)
Run (adds the full-context READER accuracy line — GATED: needs a long-context model + budget):
    python scripts/sat_scale_tiers.py --tiers S,M --reader gpt-4o

Writes games_bench/data/sat_scale_tiers.json  (consumed by scripts/make_paper_figures.py -> fig8).
"""
from __future__ import annotations
import sys, json, argparse, random, collections, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.evaluate import make_encoder
from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import game_view, route_year_generic
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4_leaderboard import _game_corpus_text
import tiktoken

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "games_bench" / "data" / "sat_scale_tiers.json"
_TOK = tiktoken.get_encoding("cl100k_base")
ntok = lambda s: len(_TOK.encode(s))

# retrieval/reference categories (same set the fair-RAG harness ranks on)
CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
        "temporal_multi_hop", "stop_early"]
K = 5                                              # matched flat-retrieval budget
TIERS = {"S": 6_000, "M": 110_000, "L": 900_000, "XL": 10_000_000}
TAU = 0.5                                          # ECS accuracy floor

READER_SYS = ("You answer a question about a board game's rules using ONLY the rules provided. "
              "Answer concisely with the value or rule asked for; if the rule was removed, say so.")


def build_pool(n_focus, n_distract, seed):
    """FOCUS games (own the questions) + DISTRACTOR games from a DISJOINT seed band (same schema,
    distinct invented vocab -> a hard, plausible needle). Returns (focus_games, distractor_games)."""
    focus = build_games(n=n_focus, seed=seed, family="a")
    # distractors from a far-away seed so no entity/vocab overlap with the focus set
    dist = build_games(n=n_distract, seed=seed + 90_000, family="a")
    focus_ids = {g["id"] for g in focus}
    dist = [g for g in dist if g["id"] not in focus_ids]
    return focus, dist


def prep_view(g, enc, pp):
    corpus = _corpus(g)
    view = game_view(g, corpus, enc, pp)
    toks = ntok(_game_corpus_text(g, corpus))
    live = view["live"]
    mat = np.stack([view["emb"][l] for l in live]) if live else np.zeros((0, 384), np.float32)
    return {"g": g, "corpus": corpus, "view": view, "tokens": toks,
            "live": live, "mat": mat}


def select_tier_pool(focus_pv, distractor_pvs, target_tokens):
    """Grow focus + whole distractor games until the pooled corpus reaches target_tokens.
    Returns (pool_pvs, achieved_tokens). Never truncates a clause/game."""
    pool = [focus_pv]
    tot = focus_pv["tokens"]
    for pv in distractor_pvs:
        if tot >= target_tokens:
            break
        pool.append(pv); tot += pv["tokens"]
    return pool, tot


def flat_recall(focus_pv, pool_pvs, enc, qp, q, accept, v):
    """Global cosine top-k over EVERY clause in the pooled corpus; is the gold answer present in
    the version-resolved top-k? (deterministic recall-in-context, no LLM)."""
    labs, mat = [], []
    for pv in pool_pvs:
        for l in pv["live"]:
            labs.append((pv, l))
        if len(pv["live"]):
            mat.append(pv["mat"])
    M = np.concatenate(mat, axis=0)
    qvec = enc([q["query"]], qp=qp)[0]
    order = np.argsort(-(M @ qvec))[:K]
    ps = []
    for i in order:
        pv, l = labs[i]
        _l, _v, t = pv["view"]["resolve_at"](l, v if pv is focus_pv else pv["view"]["max_v"])
        if t:
            ps.append(t)
    return int(bool(ok2("\n".join(ps), accept))), ntok("\n".join(ps))


def structured_recall(focus_pv, q, accept, v):
    """Exact structured selection: version-resolve the TARGET clause. Corpus-invariant by
    construction (no pool similarity). Recall is 1 whenever routing/gold are consistent."""
    tgt = q.get("target")
    if not tgt:
        return None
    _l, _v, t = focus_pv["view"]["resolve_at"](tgt, v)
    return int(bool(ok2(t or "", accept)))


def run(tiers, n_focus=4, n_distract_max=None, seeds=(101, 102, 103), reader=None,
        reader_window=128_000):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    targets = {t: TIERS[t] for t in tiers}
    max_target = max(targets.values())

    # how many distractor games we might need at the biggest tier (~ tokens/game from a probe)
    probe = prep_view(build_games(n=1, seed=1, family="a")[0], enc, pp)
    est_tok_per_game = max(probe["tokens"], 1)
    need = int(max_target / est_tok_per_game) + n_focus + 4
    if n_distract_max:
        need = min(need, n_distract_max)

    per_sys_recall = collections.defaultdict(lambda: collections.defaultdict(list))   # sys -> tier -> [hit]
    per_sys_cost = collections.defaultdict(lambda: collections.defaultdict(list))     # sys -> tier -> [tokens]
    tier_tokens = collections.defaultdict(list)
    locked_out = set()                                 # tiers where full-context exceeds the reader window
    systems = ["structured", f"flat@{K}", "full-context"]
    _fc_calls = [0]                                     # progress counter for the (slow) reader calls

    for seed in seeds:
        focus_games, dist_games = build_pool(n_focus, need, seed)
        dist_pvs = [prep_view(g, enc, pp) for g in dist_games]
        for fg in focus_games:
            focus_pv = prep_view(fg, enc, pp)
            game, corpus, view = focus_pv["g"], focus_pv["corpus"], focus_pv["view"]
            for tier, target in targets.items():
                pool_pvs, achieved = select_tier_pool(focus_pv, dist_pvs, target)
                tier_tokens[tier].append(achieved)
                # full-context reader: build the pooled prompt body ONCE per tier iter, and only if
                # the corpus fits the reader window (else the tier is LOCKED OUT — recorded, not called)
                fc_body = None
                if reader:
                    if achieved <= reader_window - 2048:
                        fc_body = "\n\n".join(_game_corpus_text(pv["g"], pv["corpus"]) for pv in pool_pvs)
                        print(f"[seed{seed} {game['id']} tier{tier}] achieved~{achieved} tok -> reader CALLS", flush=True)
                    else:
                        locked_out.add(tier)
                        print(f"[seed{seed} {game['id']} tier{tier}] achieved~{achieved} tok -> LOCKED OUT (>{reader_window})", flush=True)
                for q in game["questions"]:
                    if q["category"] not in CATS:
                        continue
                    try:
                        _gv, gold = derive_gold(game, corpus, q)
                    except Exception:
                        continue
                    accept = accept_for(game, corpus, q, gold)
                    v = route_year_generic(q["query"], game, view["max_v"])

                    sr = structured_recall(focus_pv, q, accept, v)
                    if sr is not None:
                        per_sys_recall["structured"][tier].append(sr)
                        per_sys_cost["structured"][tier].append(0)          # 0 query-time LLM tokens

                    fr, fcost = flat_recall(focus_pv, pool_pvs, enc, qp, q, accept, v)
                    per_sys_recall[f"flat@{K}"][tier].append(fr)
                    per_sys_cost[f"flat@{K}"][tier].append(fcost)

                    # full-context: COST is the whole corpus (deterministic); ACCURACY needs a reader
                    per_sys_cost["full-context"][tier].append(achieved)
                    if fc_body is not None:
                        _t0 = time.time()
                        hit = _full_context_reader(reader, fc_body, q, accept)
                        _fc_calls[0] += 1
                        print(f"  fc#{_fc_calls[0]} {tier} {q['category']:<18} hit={hit} [{time.time()-_t0:.0f}s]", flush=True)
                        if hit is not None:
                            per_sys_recall["full-context"][tier].append(hit)

    # ---- aggregate ----
    def agg(d):
        return {t: (round(sum(xs) / len(xs), 4) if xs else None) for t, xs in d.items()}
    res = {"tiers": list(tiers), "k": K, "tau": TAU, "seeds": list(seeds), "reader": reader,
           "reader_window": reader_window, "locked_out": sorted(locked_out),
           "n_focus": n_focus, "tier_tokens": {t: int(np.mean(v)) for t, v in tier_tokens.items()},
           "recall": {s: agg(per_sys_recall[s]) for s in systems},
           "cost_tokens": {s: {t: (int(np.mean(v)) if v else None) for t, v in per_sys_cost[s].items()}
                           for s in systems},
           "n_items": {s: {t: len(per_sys_recall[s][t]) for t in tiers} for s in systems}}

    # ---- effective corpus size ----
    ordered = [t for t in TIERS if t in tiers]
    ecs = {}
    for s in systems:
        best = None
        for t in ordered:
            acc = res["recall"][s].get(t)
            if acc is not None and acc >= TAU:
                best = res["tier_tokens"][t]
        ecs[s] = best                                     # None if never above tau (e.g. reader not run)
    res["effective_corpus_size"] = ecs
    OUT.write_text(json.dumps(res, indent=2))

    _report(res, systems, ordered)
    print(f"\nwrote {OUT.relative_to(REPO)}")
    return res


def _full_context_reader(reader, body, q, accept):
    """GATED: paste the whole pooled corpus (prebuilt `body`) and read. `body` already fits the
    reader window (caller checked); API errors return None and are excluded from denominators."""
    from games_bench.v4h_probes import ask, is_error
    prompt = f"{body}\n\nQuestion (answer as the rules stood at the asked time): {q['query']}\nAnswer:"
    ans = ask(reader, READER_SYS, prompt, max_tokens=80)
    if is_error(ans):
        return None
    return int(bool(ok2(ans, accept)))


def _report(res, systems, ordered):
    print(f"\n=== SCALE TIERS — recall-in-context & cost vs corpus size "
          f"(reader={res['reader'] or 'not run'}) ===")
    w = 16
    hdr = f"{'system':<14}" + "".join(f"{t+' (~'+_h(res['tier_tokens'][t])+')':>{w}}" for t in ordered)
    print(hdr); print("-" * len(hdr))
    lo = set(res.get("locked_out", []))
    for s in systems:
        cells = []
        for t in ordered:
            acc = res["recall"][s].get(t)
            if acc is not None:
                cells.append(f"{int(100*acc):>3}%")
            elif s == "full-context" and t in lo:
                cells.append("locked-out")
            elif s == "full-context":
                cells.append("reader n/a")
            else:
                cells.append("—")
        print(f"{s:<14}" + "".join(f"{c:>{w}}" for c in cells))
    print(f"\n--- query-time input tokens (cost axis) ---")
    for s in systems:
        cells = [_h(res["cost_tokens"][s].get(t)) for t in ordered]
        print(f"{s:<14}" + "".join(f"{c:>{w}}" for c in cells))
    print(f"\n--- effective corpus size (largest tier with recall >= {res['tau']}) ---")
    for s in systems:
        e = res["effective_corpus_size"][s]
        print(f"  {s:<14} {'—' if e is None else _h(e)+' tokens'}"
              + ("" if e is None else ("   (flat/unbounded within tested tiers)" if s == "structured" else "")))
    print("\nReading: structured & flat@k are ~flat as the corpus grows (fixed budget / exact selection);")
    print("the full-context reader's COST grows to the whole corpus and it is LOCKED OUT past the window,")
    print("so a bigger context window is the measured axis, not a free win. (Reader accuracy line: --reader.)")


def _h(n):
    if n is None:
        return "—"
    if n >= 1_000_000:
        return f"{n/1e6:.1f}M"
    if n >= 1_000:
        return f"{n/1e3:.0f}K"
    return str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="S,M", help="comma list from S,M,L,XL")
    ap.add_argument("--focus", type=int, default=4, help="# focus games (own the questions)")
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--reader", default=None, help="long-context LLM for the full-context accuracy line (GATED)")
    ap.add_argument("--reader-window", type=int, default=128_000,
                    help="reader context window; tiers whose corpus exceeds it are LOCKED OUT (gpt-4o=128000)")
    ap.add_argument("--distract-max", type=int, default=None, help="cap # distractor games (speed)")
    a = ap.parse_args()
    tiers = [t.strip() for t in a.tiers.split(",") if t.strip() in TIERS]
    seeds = tuple(int(s) for s in a.seeds.split(","))
    run(tiers, n_focus=a.focus, n_distract_max=a.distract_max, seeds=seeds, reader=a.reader,
        reader_window=a.reader_window)


if __name__ == "__main__":
    main()
