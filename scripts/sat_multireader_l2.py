#!/usr/bin/env python3
"""Multi-reader, full-36-game L2 answer-accuracy study + equivalence test (reviewer must-do, A-F4).

The committed L2 (sat_fair_rag.pergame_reader.json) is a 10-game / one-reader (gpt-4o) run with per-category
n as low as 10-15 — underpowered, so "fair baseline ties structured" rested on overlapping wide CIs rather
than a demonstrated equivalence. This closes that: **all 36 games**, **multiple readers**, and a **TOST
equivalence test** on the load-bearing comparison — fair flat@5 vs. our structured (text-induced) graph.

Retrieval is identical to the fair-RAG harness (reused via sat_fair_rag_eval): shared MiniLM encoder, budget
k=5, version-resolved passages. Only the reader varies (default: qwen_instruct via the free MLSpace tunnel,
plus deepseek-chat). Scored by the same audited scorer (ok2).

Equivalence: we bootstrap the accuracy DIFFERENCE (structured - fair) resampling GAMES (clustered), report a
90% CI, and declare equivalence at margin delta if that CI lies within [-delta, +delta] (the TOST-via-CI rule
for alpha=0.05). Default delta = 0.10.

Run:  python scripts/sat_multireader_l2.py --readers qwen_instruct,deepseek-chat
Writes games_bench/data/sat_multireader_l2.json
"""
from __future__ import annotations
import sys, json, argparse, random, collections, importlib.util
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from games_bench.evaluate import make_encoder
from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import game_view, route_year_generic
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4h_probes import ask, is_error

# reuse the exact retrieval-context assembly from the fair-RAG harness (no drift)
_spec = importlib.util.spec_from_file_location("sfr", str(REPO / "scripts" / "sat_fair_rag_eval.py"))
sfr = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sfr)

OUT = REPO / "games_bench" / "data" / "sat_multireader_l2.json"
K = sfr.K
CATS = sfr.CATS
SYS_LABEL = {f"sim@{K}": "fair (flat@5)", f"graph-induced@{K}": "structured"}


def evaluate(readers, na, nb):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    games = build_games(family="a")[:na] + build_games(family="b")[:nb]
    rows = []                                            # (reader, system, gid, cat, hit)
    n_err = collections.Counter()
    for gi, game in enumerate(games):
        corpus = _corpus(game)
        view = game_view(game, corpus, enc, pp)
        live = view["live"]; emb = view["emb"]
        if not live:
            continue
        M = np.stack([emb[l] for l in live])
        qs = [q for q in game["questions"] if q["category"] in CATS]
        print(f"[{gi+1}/{len(games)}] {game['id']}: {len(qs)} Qs x {len(readers)} readers", flush=True)
        for qi, q in enumerate(qs):
            try:
                _gv, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            a = accept_for(game, corpus, q, gold)
            query = q["query"]                           # templates only (matches committed L2)
            qvec = enc([query], qp=qp)[0]
            v = route_year_generic(query, game, view["max_v"])
            ranked = [live[i] for i in np.argsort(-(M @ qvec))]
            ctxs = sfr.assemble(view, ranked, ranked[0], qvec, K)
            for sysname in (f"sim@{K}", f"graph-induced@{K}"):
                ps = sfr.passages(view, ctxs[sysname], v)
                prompt = sfr.build_prompt(ps, query)
                for reader in readers:
                    ans = ask(reader, sfr.READER_SYS, prompt, max_tokens=80)
                    if is_error(ans):
                        n_err[reader] += 1
                        # store the error row too (supervisor review minor #3: dropped API
                        # calls were unauditable — no identifiers, no error record)
                        rows.append((reader, sysname, game["id"], q["category"], None, qi, str(ans)[:120]))
                        continue
                    rows.append((reader, sysname, game["id"], q["category"], int(bool(ok2(ans, a))), qi, ans))
    if sum(n_err.values()):
        print("  (excluded API-error calls:", dict(n_err), ")")
    return rows


def _acc(rows, reader, sysname, gids):
    sel = [r for r in rows if r[0] == reader and r[1] == sysname and r[2] in gids and r[4] is not None]
    return (sum(r[4] for r in sel) / len(sel), len(sel)) if sel else (None, 0)


def summarize(rows, readers, delta=0.10, boot=2000, seed=0):
    gids = sorted({r[2] for r in rows})
    rng = random.Random(seed)
    fair, struct = f"sim@{K}", f"graph-induced@{K}"
    out = {"readers": readers, "delta": delta, "per_reader": {}, "pooled": {}}

    def diff_ci(sub_readers):
        # bootstrap the pooled (structured - fair) accuracy difference, resampling GAMES.
        # A game drawn k times in a resample contributes its items k times (multiplicity-preserving,
        # as in sat_fair_rag_eval.summarize). The earlier `r[2] in set(sample_gids)` membership test
        # collapsed multiplicity and yielded an anti-conservative (too-narrow) CI — audit finding F4.
        by_game = collections.defaultdict(list)
        for r in rows:
            if r[4] is None:
                continue
            if r[0] in sub_readers:
                by_game[r[2]].append((r[1], r[4]))
        def pooled_acc(sample_gids, sysname):
            num = den = 0
            for gid in sample_gids:
                for s, hit in by_game.get(gid, ()):
                    if s == sysname:
                        den += 1; num += hit
            return (num / den) if den else None
        f0, s0 = pooled_acc(gids, fair), pooled_acc(gids, struct)
        diffs = []
        for _ in range(boot):
            samp = [rng.choice(gids) for _ in gids]
            f, s = pooled_acc(samp, fair), pooled_acc(samp, struct)
            if f is not None and s is not None:
                diffs.append(s - f)
        lo, hi = (np.percentile(diffs, 5), np.percentile(diffs, 95)) if diffs else (None, None)
        lo95, hi95 = (np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)) if diffs else (None, None)
        equiv = (lo is not None and -delta <= lo and hi <= delta)
        margins = {f"pm{int(m*100)}": bool(lo is not None and -m <= lo and hi <= m)
                   for m in (0.10, 0.05, 0.02)}
        return {"fair": round(f0, 3), "structured": round(s0, 3), "diff": round(s0 - f0, 3),
                "diff90ci": [round(lo, 3), round(hi, 3)],
                "diff95ci": [round(lo95, 3), round(hi95, 3)],
                "tost_margin_sensitivity": margins, "equivalent_at_delta": bool(equiv)}

    for reader in readers:
        r = {}
        for sysname, lbl in SYS_LABEL.items():
            acc, n = _acc(rows, reader, sysname, set(gids))
            r[lbl] = {"acc": round(acc, 3) if acc is not None else None, "n": n}
        r["equivalence"] = diff_ci([reader])
        out["per_reader"][reader] = r
    out["pooled"] = diff_ci(readers)
    return out


def reanalyze(delta=0.10):
    """Analysis-only re-run (audit F4): recompute the cluster bootstrap from the stored per-item
    rows in the released artifact — no LLM calls — with the multiplicity fix, and append a
    'corrected_bootstrap' block. The original per_reader/pooled blocks are left untouched for the
    record (they are the as-released, anti-conservative numbers)."""
    art = json.loads(OUT.read_text())
    rows = [tuple(r) for r in art["rows"]]
    readers = art["readers"]
    res = summarize(rows, readers, delta=delta)
    per_cat = {}
    for cat in sorted({r[3] for r in rows}):
        per_cat[cat] = summarize([r for r in rows if r[3] == cat], readers, delta=delta)["pooled"]
    art["corrected_bootstrap"] = {
        "note": ("Recomputed from the stored per-item rows after fixing the cluster bootstrap "
                 "(audit finding F4): the released numbers were computed with "
                 "`r[2] in set(sample_gids)`, so a game drawn k times in a resample counted only "
                 "once — an anti-conservative (too-narrow) CI. This block preserves resample "
                 "multiplicity (a game drawn k times contributes its items k times). The original "
                 "per_reader/pooled blocks above are kept as released, for the record; cite these "
                 "corrected numbers instead. No LLM calls were re-run; only the bootstrap changed."),
        "delta": delta,
        "per_reader": {r: res["per_reader"][r]["equivalence"] for r in readers},
        "pooled": res["pooled"],
        "per_category_pooled": per_cat,
    }
    OUT.write_text(json.dumps(art, indent=2))

    print("=== Corrected (multiplicity-preserving) cluster bootstrap — audit F4 re-analysis ===")
    for reader in readers:
        e = res["per_reader"][reader]["equivalence"]
        print(f"  reader = {reader}: fair {e['fair']:.3f}  structured {e['structured']:.3f}"
              f"  diff {e['diff']:+.3f}  90% CI [{e['diff90ci'][0]:+.3f},{e['diff90ci'][1]:+.3f}]"
              f"  equivalent@±{int(100*delta)}%: {'YES' if e['equivalent_at_delta'] else 'no'}")
    p = res["pooled"]
    print(f"  POOLED: fair {p['fair']:.3f}  structured {p['structured']:.3f}  diff {p['diff']:+.3f}"
          f"  90% CI [{p['diff90ci'][0]:+.3f},{p['diff90ci'][1]:+.3f}]"
          f"  equivalent@±{int(100*delta)}%: {'YES' if p['equivalent_at_delta'] else 'no'}")
    print("  per-category (pooled readers):")
    for cat, e in per_cat.items():
        print(f"    {cat:20s} fair {e['fair']:.3f}  structured {e['structured']:.3f}"
              f"  diff {e['diff']:+.3f}  90% CI [{e['diff90ci'][0]:+.3f},{e['diff90ci'][1]:+.3f}]")
    print(f"\nwrote corrected_bootstrap block into {OUT.relative_to(REPO)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readers", default="qwen_instruct,deepseek-chat")
    ap.add_argument("--na", type=int, default=24)
    ap.add_argument("--nb", type=int, default=12)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--reanalyze", action="store_true",
                    help="recompute the bootstrap/TOST from the stored artifact rows (no LLM calls); "
                         "appends a 'corrected_bootstrap' block to the artifact")
    a = ap.parse_args()
    if a.reanalyze:
        return reanalyze(delta=a.delta)
    readers = [x.strip() for x in a.readers.split(",") if x.strip()]
    rows = evaluate(readers, a.na, a.nb)
    res = summarize(rows, readers, delta=a.delta)
    res["rows"] = [list(r) for r in rows]
    OUT.write_text(json.dumps(res, indent=2))

    print("\n=== Multi-reader L2 answer accuracy (all 36 games) — fair flat@5 vs structured ===")
    for reader in readers:
        r = res["per_reader"][reader]; e = r["equivalence"]
        print(f"\n  reader = {reader}  (n={r['fair (flat@5)']['n']} per system)")
        print(f"    fair (flat@5): {int(100*r['fair (flat@5)']['acc'])}%   structured: {int(100*r['structured']['acc'])}%"
              f"   diff = {int(100*e['diff']):+d}%   90% CI [{int(100*e['diff90ci'][0]):+d},{int(100*e['diff90ci'][1]):+d}]"
              f"   equivalent@±{int(100*res['delta'])}%: {'YES' if e['equivalent_at_delta'] else 'no'}")
    p = res["pooled"]
    print(f"\n  POOLED across readers: fair {int(100*p['fair'])}%  structured {int(100*p['structured'])}%"
          f"  diff {int(100*p['diff']):+d}%  90% CI [{int(100*p['diff90ci'][0]):+d},{int(100*p['diff90ci'][1]):+d}]"
          f"  equivalent@±{int(100*res['delta'])}%: {'YES' if p['equivalent_at_delta'] else 'no'}")
    print("\nReading: a fair baseline and the structured index are EQUIVALENT if the 90% CI of their answer-"
          "accuracy difference lies within ±delta — a demonstrated tie, not just overlapping wide CIs.")
    print(f"\nwrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    raise SystemExit(main())
