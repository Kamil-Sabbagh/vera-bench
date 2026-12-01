#!/usr/bin/env python3
"""SAT-Graph FAIR top-k RAG evaluation (Option B) — the decisive fair-baseline experiment.

Both adversarial judges rejected the retracted headline ('implicit multi-hop: similarity 0%,
graph 100% -> structure is necessary') as an EVALUATION ARTIFACT: the similarity baseline was
capped at top-1 while only the graph was allowed to traverse, on 12 reskins of one template,
with no CIs and curated (oracle) edges. This harness re-runs the comparison fairly:

  * SAME structurally-diverse benchmark: v4h_gen.build_games families A+B (distinct role graphs,
    chain depth 2-3, >=3 paraphrase templates per category). Fixes the effective-n=1 finding.
  * MATCHED retrieval budget k: every system assembles the SAME number of passages.
  * Cluster-bootstrap 95% CIs over games. Fixes the no-CI finding.
  * Two layers:
      L1 (deterministic, NO LLM): recall-in-context — is the gold ANSWER present in the k
         assembled, version-resolved passages? Directly tests the judges' point: does flat
         top-k retrieval ALREADY contain the answer the graph claims to uniquely reach?
      L2 (LLM reader, needs the Qwen tunnel): feed the k passages to a reader and score the
         free-text answer with the SAME audited scorer (accept_for/ok2). Tests DISAMBIGUATION:
         can the reader pick the answer out of flat top-k, or does the graph's focused chain help?

Systems (differ ONLY in which passages they assemble; same reader/scorer):
  sim@1           : top-1 by cosine                         (the OLD artifact baseline)
  sim@k           : top-k by cosine, version-resolved       (the FAIR baseline)
  graph-induced@k : anchor(top-1) + edges INDUCED FROM TEXT, padded to k by cosine  (realistic)
  graph-oracle@k  : anchor(top-1) + CURATED edges,           padded to k by cosine  (CEILING)

Honest test: if sim@k already has the answer in context as often as graph-oracle@k, the
structural RETRIEVAL win is an artifact of the k=1 cap. The graph may still earn a win on
DISAMBIGUATION (L2) or BUDGET STRESS (see --pool). Both are reported; nothing is assumed.

Run (L1 only, no tunnel):   python scripts/sat_fair_rag_eval.py
Run (L1+L2 with reader):    python scripts/sat_fair_rag_eval.py --reader qwen_8b
Budget stress (cross-game distractors): add --pool
Writes games_bench/data/sat_fair_rag.json
"""
from __future__ import annotations
import sys, json, argparse, random, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.evaluate import make_encoder
from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import game_view, route_year_generic
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "games_bench" / "data" / "sat_fair_rag.json"

# categories where retrieval/reference-following is actually exercised
CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
        "temporal_multi_hop", "stop_early"]
K = 5                                            # matched retrieval budget for the headline

READER_SYS = ("You answer questions about a board game's rules using ONLY the provided rule "
              "excerpts. Answer concisely with the value or rule asked for. If the rule was "
              "removed/repealed, say so. Give your single best concise answer.")


def graph_path(refsmap, start, view, qvec, max_h=4):
    """Ordered clauses on the traversed chain (start + each hop). Branching is similarity-guided,
    identical policy for oracle and induced graphs (same as v4h_eval.traverse)."""
    cur, seen, path = start, {start}, [start]
    z = np.zeros_like(qvec)
    for _ in range(max_h):
        outs = [d for d in refsmap.get(cur, []) if d not in seen]
        if not outs:
            break
        nxt = outs[0] if len(outs) == 1 else max(
            outs, key=lambda d: float(view["emb"].get(d, z) @ qvec) if d in view["emb"] else -1.0)
        path.append(nxt); seen.add(nxt); cur = nxt
    return path


def pad(ctx, ranked, k):
    """Pad an assembled context up to budget k using the next-best similarity clauses."""
    out = list(dict.fromkeys(ctx))
    for c in ranked:
        if len(out) >= k:
            break
        if c not in out:
            out.append(c)
    return out[:k]


def assemble(view, ranked, located, qvec, k):
    """Return {system: [clause labels]} — the passages each system feeds the reader, all size <=k."""
    return {
        "sim@1":           ranked[:1],
        f"sim@{k}":        ranked[:k],
        f"graph-induced@{k}": pad(graph_path(view["induced_refs"], located, view, qvec), ranked, k),
        f"graph-oracle@{k}":  pad(graph_path(view["oracle_refs"],  located, view, qvec), ranked, k),
    }


def passages(view, ctx, v):
    """Version-resolved text for each clause in the context (drop empties)."""
    out = []
    for lbl in ctx:
        _l, _v, t = view["resolve_at"](lbl, v)
        if t:
            out.append(t)
    return out


def build_prompt(ps, query):
    body = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(ps))
    return f"Relevant rule excerpts (as in force at the asked time):\n\n{body}\n\nQuestion: {query}\nAnswer:"


def evaluate(reader=None, n_a=24, n_b=24, use_para=True, pool=False):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    games = build_games(family="a")[:n_a] + build_games(family="b")[:n_b]
    views = {}
    for g in games:
        corpus = _corpus(g)
        views[g["id"]] = (g, corpus, game_view(g, corpus, enc, pp))

    # optional cross-game distractor pool (budget-stress): a single retrieval space of every
    # clause across all games. The answer still lives in one game; flat top-k now competes with
    # G x more distractors, so recall@k can drop — the only regime where structure may earn a win.
    pool_emb = pool_lab = None
    if pool:
        pool_lab, vecs = [], []
        for gid, (g, _c, v) in views.items():
            for l in v["live"]:
                pool_lab.append((gid, l)); vecs.append(v["emb"][l])
        pool_emb = np.stack(vecs)

    SYS = ["sim@1", f"sim@{K}", f"graph-induced@{K}", f"graph-oracle@{K}"]
    if pool:
        SYS.insert(2, f"route→sim@{K}")                  # fair two-stage baseline (judges' demand)
    rows = []                                            # per (system, layer): (gid, cat, phr, hit)
    ask = None
    if reader:
        from games_bench.v4h_probes import ask as _ask, is_error
        ask = (_ask, is_error)

    for gid, (game, corpus, view) in views.items():
        live = view["live"]; emb = view["emb"]
        M = np.stack([emb[l] for l in live])
        implicit = bool(game.get("_struct", {}).get("implicit_xref"))
        for q in game["questions"]:
            if q["category"] not in CATS:
                continue
            try:
                _gv, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            a = accept_for(game, corpus, q, gold)
            phrasings = [("tmpl", q["query"])]
            if use_para:
                phrasings += [("para", p) for p in (q.get("paraphrases") or [])]
            for phr, query in phrasings:
                qvec = enc([query], qp=qp)[0]
                v = route_year_generic(query, game, view["max_v"])
                if pool:
                    # FAIR scale test: BOTH systems localize over the GLOBAL pool (cross-game
                    # distractors). The graph may traverse only if its global top-1 actually lands
                    # in the right document (it pays the document-routing cost, same as flat).
                    order = [pool_lab[i] for i in np.argsort(-(pool_emb @ qvec))]
                    glob_gid = [g2 for (g2, l) in order]
                    glob_lab = [l for (g2, l) in order]
                    routed_ok = (glob_gid[0] == gid)                    # global top-1 in the right game?
                    located = glob_lab[0] if routed_ok else None        # graph anchor = GLOBAL top-1
                    sim1 = [glob_lab[0]] if glob_gid[0] == gid else []
                    # flat baseline: this game's members of the GLOBAL top-k (others carry no answer here)
                    simk = [glob_lab[i] for i in range(min(K, len(glob_lab))) if glob_gid[i] == gid]
                    # graph = HYBRID: structural neighbors FIRST, then fill budget K with the SAME
                    # flat top-k (so graph differs from flat ONLY by the structural clauses it adds).
                    def hybrid(refs):
                        if not routed_ok:
                            return []                                   # wrong document -> graph fails too
                        st = graph_path(refs, located, view, qvec)
                        return (st + [l for l in simk if l not in st])[:K]
                    # FAIR two-stage baseline: route to the doc (same implicit router the graph
                    # uses — global top-1's game), THEN within-document flat top-k. This is the
                    # baseline a reviewer demands; it isolates the structural effect from routing.
                    if routed_ok:
                        in_doc = [live[i] for i in np.argsort(-(M @ qvec))][:K]
                    else:
                        in_doc = []
                    ctxs = {"sim@1": sim1, f"sim@{K}": simk, f"route→sim@{K}": in_doc,
                            f"graph-induced@{K}": hybrid(view["induced_refs"]),
                            f"graph-oracle@{K}": hybrid(view["oracle_refs"])}
                else:
                    ranked = [live[i] for i in np.argsort(-(M @ qvec))]
                    located = ranked[0]
                    ctxs = assemble(view, ranked, located, qvec, K)
                for s in SYS:
                    ps = passages(view, ctxs[s], v)
                    # L1: recall-in-context (deterministic)
                    hit_l1 = int(bool(ok2("\n".join(ps), a)))
                    rows.append((s, "L1", gid, q["category"], phr, implicit, hit_l1))
                    # L2: reader (optional)
                    if ask:
                        fn, is_err = ask
                        ans = fn(reader, READER_SYS, build_prompt(ps, query), max_tokens=80)
                        if is_err(ans):
                            continue                      # exclude API errors from denominators
                        rows.append((s, "L2", gid, q["category"], phr, implicit, int(bool(ok2(ans, a)))))
    return SYS, rows


def summarize(SYS, rows, layer, seed=0, boot=1000):
    """Per (system, category) mean +/- cluster-bootstrap 95% CI (resample games)."""
    sub = [r for r in rows if r[1] == layer]
    cats = [c for c in CATS if any(r[3] == c for r in sub)] + ["OVERALL"]
    by_game = collections.defaultdict(list)
    for s, _ly, gid, cat, phr, imp, hit in sub:
        by_game[gid].append((s, cat, hit))
    gids = list(by_game)
    rng = random.Random(seed)

    def acc(sample_gids, s, cat):
        num = den = 0
        for gid in sample_gids:
            for (ss, cc, hit) in by_game[gid]:
                if ss == s and (cat == "OVERALL" or cc == cat):
                    den += 1; num += hit
        return (num / den) if den else None

    table = {}
    for s in SYS:
        table[s] = {}
        for cat in cats:
            point = acc(gids, s, cat)
            if point is None:
                table[s][cat] = None; continue
            bs = []
            for _ in range(boot):
                samp = [rng.choice(gids) for _ in gids]
                val = acc(samp, s, cat)
                if val is not None:
                    bs.append(val)
            lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (point, point)
            n = sum(1 for r in sub if r[0] == s and (cat == "OVERALL" or r[3] == cat))
            table[s][cat] = {"acc": round(point, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": n}
    return cats, table


def show(SYS, rows, layer, title):
    cats, table = summarize(SYS, rows, layer)
    print(f"\n=== {title} ===")
    w = 22
    print(f"{'question type':<20}" + "".join(f"{s:>{w}}" for s in SYS))
    print("-" * (20 + w * len(SYS)))
    for cat in cats:
        cells = []
        for s in SYS:
            c = table[s][cat]
            cells.append("—" if c is None else f"{int(100*c['acc'])}% [{int(100*c['lo'])}-{int(100*c['hi'])}]")
        print(f"{cat:<20}" + "".join(f"{x:>{w}}" for x in cells))
    return table


def show_split(SYS, rows, layer, seed=1, boot=1000):
    """The honesty check: cross-reference recall split by the generator's implicit_xref flag.
    The IMPLICIT case is the one that matters (explicit refs are followable by a regex text-parser;
    implicit-edge extraction is the 0/43 held-out open problem)."""
    XCATS = ["cross_ref", "temporal_cross_ref", "temporal_multi_hop"]
    sub = [r for r in rows if r[1] == layer and r[3] in XCATS]
    by_game = collections.defaultdict(list)
    for s, _ly, gid, cat, phr, imp, hit in sub:
        by_game[gid].append((s, cat, imp, hit))
    gids = list(by_game); rng = random.Random(seed)

    def acc(sample, s, cat, imp):
        num = den = 0
        for gid in sample:
            for (ss, cc, ii, hit) in by_game[gid]:
                if ss == s and cc == cat and ii == imp:
                    den += 1; num += hit
        return (num / den, den) if den else (None, 0)

    print(f"\n=== {layer}: cross-reference recall split by IMPLICIT vs EXPLICIT references ===")
    w = 22
    for cat in XCATS:
        for imp, tag in [(True, "IMPLICIT"), (False, "explicit")]:
            cells = []
            any_n = 0
            for s in SYS:
                point, n = acc(gids, s, cat, imp); any_n = max(any_n, n)
                if point is None:
                    cells.append("—"); continue
                bs = [acc([rng.choice(gids) for _ in gids], s, cat, imp)[0] for _ in range(boot)]
                bs = [b for b in bs if b is not None]
                lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (point, point)
                cells.append(f"{int(100*point)}% [{int(100*lo)}-{int(100*hi)}]")
            if any_n:
                print(f"{cat+' / '+tag:<22}" + "".join(f"{x:>{w}}" for x in cells) + f"   (n≈{any_n})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default=None, help="LLM reader for L2 (e.g. qwen_8b). Omit = L1 only.")
    ap.add_argument("--na", type=int, default=24)
    ap.add_argument("--nb", type=int, default=24)
    ap.add_argument("--no-para", action="store_true")
    ap.add_argument("--pool", action="store_true", help="cross-game distractor pool (budget stress)")
    args = ap.parse_args()

    SYS, rows = evaluate(reader=args.reader, n_a=args.na, n_b=args.nb,
                         use_para=not args.no_para, pool=args.pool)
    print(f"SAT-Graph FAIR top-k RAG eval — families A+B, k={K}, "
          f"{'POOLED distractors' if args.pool else 'per-game retrieval'}, "
          f"{'reader='+args.reader if args.reader else 'L1 only (no reader)'}")
    t1 = show(SYS, rows, "L1", "L1: recall-in-context (is the answer in the k passages?) — DETERMINISTIC")
    show_split(SYS, rows, "L1")
    t2 = None
    if args.reader:
        t2 = show(SYS, rows, "L2", f"L2: end-to-end answer accuracy (reader={args.reader}) — same scorer")
        show_split(SYS, rows, "L2")
    print("\nReading:")
    print(" • If sim@k ≈ graph-oracle@k on L1, the retrieval gap was a top-1-cap artifact (judges' F1).")
    print(" • graph-oracle uses CURATED edges (ceiling); graph-induced is the realistic system.")
    print(" • L2 tests disambiguation: can the reader USE flat top-k, or does the graph chain help?")
    tag = "pool" if args.pool else "pergame"
    if args.reader:
        tag += "_reader"                                 # don't clobber the no-reader L1 artifact
    out = OUT.with_name(f"sat_fair_rag.{tag}.json")
    out.write_text(json.dumps({"systems": SYS, "k": K, "pool": args.pool, "reader": args.reader,
                               "L1": t1, "L2": t2,
                               "rows": [list(r) for r in rows]}, indent=2))
    print(f"\nwrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
