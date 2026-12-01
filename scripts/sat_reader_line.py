#!/usr/bin/env python3
"""Full-context READER accuracy line for the scale-tier figure (fig8) — decoupled + RESUMABLE.

The deterministic structured/flat@5 recall lines in sat_scale_tiers.json (94/81/74) are expensive to
reproduce and MUST stay byte-identical to the committed prose. So instead of re-running the whole tier
sweep with a reader (which would recompute those lines and risk drift), this runs ONLY the gated
full-context reader over the SAME tier construction (same seeds/pools via the shared scale_tiers
internals) and MERGES the full-context line back into the artifact.

Why resumable: the reader calls at tier M are ~111K-token prompts; the free Qwen tunnel can drop under
sustained load. Every call is cached to disk keyed by (seed, game, tier, category, query). If the tunnel
dies, reconnect and re-run — cached calls are skipped and it continues where it stopped. On a run of
consecutive API errors it aborts early telling you to reconnect (so you never silently score errors as
misses — the reviewer's rule).

Run:  python scripts/sat_reader_line.py --reader qwen_instruct --reader-window 160000 --seeds 101,102,103
Merges full-context recall + locked_out + effective_corpus_size into games_bench/data/sat_scale_tiers.json
"""
from __future__ import annotations
import sys, json, argparse, importlib.util
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for
from games_bench.v4h_eval import route_year_generic
from games_bench.evaluate import make_encoder

_spec = importlib.util.spec_from_file_location("st", str(REPO / "scripts" / "sat_scale_tiers.py"))
st = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(st)

OUT = REPO / "games_bench" / "data" / "sat_scale_tiers.json"
CACHE = REPO / "games_bench" / "data" / "_reader_line_cache.json"


def _load_cache():
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def run(reader, reader_window, seeds, n_focus=4):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    tiers = ["S", "M", "L"]
    targets = {t: st.TIERS[t] for t in tiers}
    # size the distractor pool for the biggest tier (mirror scale_tiers.run)
    probe = st.prep_view(st.build_games(n=1, seed=1, family="a")[0], enc, pp)
    need = int(max(targets.values()) / max(probe["tokens"], 1)) + n_focus + 4

    cache = _load_cache()
    recall = {t: [] for t in tiers}
    locked_out = set()
    n_call = 0
    consec_err = 0

    for seed in seeds:
        focus_games, dist_games = st.build_pool(n_focus, need, seed)
        dist_pvs = [st.prep_view(g, enc, pp) for g in dist_games]
        for fg in focus_games:
            focus_pv = st.prep_view(fg, enc, pp)
            game, corpus, view = focus_pv["g"], focus_pv["corpus"], focus_pv["view"]
            for tier, target in targets.items():
                pool_pvs, achieved = st.select_tier_pool(focus_pv, dist_pvs, target)
                if achieved > reader_window - 2048:
                    locked_out.add(tier)
                    print(f"[seed{seed} {game['id']} tier{tier}] ~{achieved} tok -> LOCKED OUT", flush=True)
                    continue
                body = "\n\n".join(st._game_corpus_text(pv["g"], pv["corpus"]) for pv in pool_pvs)
                print(f"[seed{seed} {game['id']} tier{tier}] ~{achieved} tok -> reader calls", flush=True)
                for q in game["questions"]:
                    if q["category"] not in st.CATS:
                        continue
                    try:
                        _gv, gold = derive_gold(game, corpus, q)
                    except Exception:
                        continue
                    accept = accept_for(game, corpus, q, gold)
                    v = route_year_generic(q["query"], game, view["max_v"])
                    key = f"{seed}|{game['id']}|{tier}|{q['category']}|{q['query']}"
                    if key in cache:
                        recall[tier].append(cache[key]); continue
                    hit = st._full_context_reader(reader, body, q, accept)   # None on API error
                    n_call += 1
                    if hit is None:
                        consec_err += 1
                        print(f"  fc#{n_call} {tier} {q['category']:<18} API-ERROR ({consec_err} in a row)", flush=True)
                        if consec_err >= 6:
                            _save(cache)
                            print("\n*** 6 consecutive API errors — tunnel is likely down. Reconnect the SSH "
                                  "tunnel and re-run this script; cached calls will be skipped (resume). ***")
                            return None
                        continue
                    consec_err = 0
                    cache[key] = int(hit); recall[tier].append(int(hit))
                    print(f"  fc#{n_call} {tier} {q['category']:<18} hit={hit}", flush=True)
                    if n_call % 10 == 0:
                        _save(cache)
    _save(cache)
    return {t: recall[t] for t in tiers}, sorted(locked_out)


def _save(cache):
    CACHE.write_text(json.dumps(cache))


def merge(recall_by_tier, locked_out, n_focus=None, seeds=None):
    d = json.loads(OUT.read_text())
    tiers = d["tiers"]
    # SAME-SAMPLE GUARD (supervisor review MW5): refuse to merge a reader line generated
    # under a different sample than the artifact's deterministic lines — the committed
    # artifact once mixed a 3-focus flat sample with a 4-focus reader sample.
    if n_focus is not None and d.get("n_focus") is not None and n_focus != d["n_focus"]:
        raise SystemExit(f"MERGE REFUSED: reader n_focus={n_focus} != artifact n_focus={d['n_focus']}")
    if seeds is not None and d.get("seeds") is not None and list(seeds) != list(d["seeds"]):
        raise SystemExit(f"MERGE REFUSED: reader seeds={seeds} != artifact seeds={d['seeds']}")
    flat_n = d.get("n_items", {}).get(next((k for k in d.get("recall", {}) if k.startswith("flat@")), ""), {})
    for t, n in {t: len(recall_by_tier.get(t, [])) for t in tiers}.items():
        if flat_n.get(t) is not None and n > flat_n[t]:
            raise SystemExit(f"MERGE REFUSED: tier {t} has {n} reader items > {flat_n[t]} flat items — not a subset sample")
    fc_recall = {t: (round(float(np.mean(recall_by_tier.get(t, []))), 4) if recall_by_tier.get(t) else None)
                 for t in tiers}
    fc_n = {t: len(recall_by_tier.get(t, [])) for t in tiers}
    d["recall"]["full-context"] = fc_recall
    d["n_items"]["full-context"] = fc_n
    d["locked_out"] = locked_out
    # effective corpus size for full-context = largest tier still >= TAU (and actually run)
    ordered = [t for t in ["S", "M", "L", "XL"] if t in tiers]
    best = None
    for t in ordered:
        acc = fc_recall.get(t)
        if acc is not None and acc >= d["tau"]:
            best = d["tier_tokens"][t]
    d.setdefault("effective_corpus_size", {})["full-context"] = best
    d["reader"] = d.get("reader") or "merged"
    OUT.write_text(json.dumps(d, indent=2))
    return fc_recall, fc_n, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="qwen_instruct")
    ap.add_argument("--reader-window", type=int, default=160_000)
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--focus", type=int, default=4)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    out = run(a.reader, a.reader_window, seeds, a.focus)
    if out is None:
        return 1                                      # aborted on tunnel death; resume by re-running
    recall_by_tier, locked_out = out
    fc_recall, fc_n, best = merge(recall_by_tier, locked_out, n_focus=a.focus, seeds=seeds)
    print("\n=== full-context reader line (merged into sat_scale_tiers.json) ===")
    for t in ["S", "M", "L"]:
        acc = fc_recall.get(t); n = fc_n.get(t, 0)
        cell = "LOCKED OUT" if t in locked_out else (f"{int(100*acc)}% (n={n})" if acc is not None else "n/a")
        print(f"  tier {t}: {cell}")
    print(f"  effective corpus size (full-context, tau={json.loads(OUT.read_text())['tau']}): "
          f"{best} tokens" if best else "  effective corpus size (full-context): below tau at all run tiers")
    print(f"\nmerged into {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    raise SystemExit(main())
