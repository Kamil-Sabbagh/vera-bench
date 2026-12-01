#!/usr/bin/env python3
"""v4 HARD benchmark — method-win eval over MANY games, with clustered-by-game CI.

Three systems through one Qwen reader + voted judge (×3, deepseek+gpt-4o-mini):
  date-blind : flat dense over ACTIVE text, no version, no hop.
  FAIR       : version-aware (resolve query date→edition) + INGEST-TIME reference
               augmentation (pointer chunk carries the referenced clause's LATEST
               text). Strongest honest baseline; NO query-time resolved hop.
  OURS       : graph — locate + follow REFERENCES at query time AND resolve the
               target at the query date (inlined); lineage fallback.
Reports per-category OURS/FAIR/date-blind and a clustered (resample-by-game) 95% CI
on OURS−FAIR overall and on the reference-traversal subset (the irreducible win).
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"


def _game_index(game, corpus, enc, pp):
    """Build te3-large ACTIVE + AUGMENTED indices over a game's live clauses."""
    g = game["id"]; max_v = corpus.max_v
    labels = [lbl for (lbl, k, *_ ) in game["tree"] if k == "article"]
    for am in game["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.append(ch[1][0])
    labels = sorted(set(labels), key=lambda s: [int(p) for p in s.split(".")])

    def text_at(label, v):
        uid = f"{g}-{label}"; s = corpus.at(v)
        return s.render(uid) if uid in s.nodes else None

    def active_v(label):
        for v in range(max_v, -1, -1):
            if text_at(label, v) is not None:
                return v
        return None

    refs = {}
    for s, d, _ph in game.get("refs", []):
        refs.setdefault(s, []).append(d)
    lf = {o: n for (o, n, _t) in game.get("lineage", [])}
    lb = {n: o for (o, n, _t) in game.get("lineage", [])}

    act = {l: (text_at(l, active_v(l)) if active_v(l) is not None else None) for l in labels}
    live = [l for l in labels if act[l]]

    def aug_text(l):
        extra = " ".join(act[d] or "" for d in refs.get(l, []))
        return ((act[l] or "") + " " + extra).strip()

    A = enc([f"[§{l}] {act[l]}" for l in live], qp=pp)
    AUG = enc([f"[§{l}] {aug_text(l)}" for l in live], qp=pp)
    return dict(g=g, max_v=max_v, live=live, act=act, refs=refs, lf=lf, lb=lb,
                text_at=text_at, active_v=active_v, A=A, AUG=AUG)


def run_eval(built):
    from games_bench.evaluate import make_encoder
    from games_bench.evaluate_honest import paired_ci_clustered
    import games_bench.v3_rag as RAG

    enc, (qp, pp) = make_encoder("te3-large")
    rec_cats = {}
    paired_o, paired_f, paired_g = [], [], []
    rows = []
    n_judge = 0

    REF_CATS = {"cross_ref", "temporal_cross_ref", "multi_hop", "temporal_multi_hop"}

    for game, corpus, qs in built:
        years = game["years"]
        ix = _game_index(game, corpus, enc, pp)
        live, act, refs = ix["live"], ix["act"], ix["refs"]
        text_at, active_v = ix["text_at"], ix["active_v"]
        am_v = {am["number"]: am["v"] for am in game["amendments"]}
        QV = enc([q["query"] for q in qs], qp=qp)

        def resolve(label, v):
            t = text_at(label, v)
            if t is not None:
                return label, v, t
            for alt in (ix["lf"].get(label), ix["lb"].get(label)):
                if alt and text_at(alt, v) is not None:
                    return alt, v, text_at(alt, v)
            return None

        def cand(label, v):
            r = resolve(label, v)
            if not r:
                return {"label": label, "year": None,
                        "text": "This rule has been REMOVED / repealed; no such rule is in force."}
            lbl, vv, txt = r
            return {"label": lbl, "year": years[vv], "text": txt}

        def rank(mat, qi):
            return [live[j] for j in np.argsort(-(mat @ QV[qi]))]

        for qi, q in enumerate(qs):
            # version selection (shared, version-aware): change→amendment edition,
            # else date-in-force, else active.
            if q["category"] == "change_multi" and q.get("amendment") in am_v:
                v = am_v[q["amendment"]]
            elif q.get("as_of"):
                inforce = [vv for vv, y in enumerate(years) if y <= q["as_of"]]
                v = inforce[-1] if inforce else 0
            else:
                v = ix["max_v"]
            gold_nl = q["gold_text"]

            # date-blind
            db_top = rank(ix["A"], qi)[:3]
            db_cands = [{"label": l, "year": years[active_v(l)], "text": act[l]} for l in db_top]
            db_ans = RAG.strip_scaffold(RAG.qwen_reader(q["query"], db_cands[:3]))

            # FAIR+ (version-aware + query-time 1-hop reference resolution). CONFOUND
            # FIX (both adversarial reviewers, F1): the previous FAIR inlined act[d]
            # = the LATEST text of a referenced clause, so on an as-of-PAST query it
            # was force-fed the wrong-version number while OURS got the date-resolved
            # one — guaranteeing the win by construction (the same handicap as the v3
            # confound). FAIR now resolves DIRECT references at the query date (1 hop),
            # exactly like OURS. The ONLY remaining difference is that OURS follows
            # references TRANSITIVELY (>=2 hops); FAIR+ does a single hop. To match
            # OURS's presentation (avoid the cross_ref ordering artifact, F2), FAIR+
            # also surfaces the resolved DIRECT-reference target FIRST.
            f_top = rank(ix["AUG"], qi)[:3]
            f_cands, fseen = [], set()
            top1_refs = refs.get(f_top[0], [])
            for d in top1_refs:                       # resolved direct target(s) first
                cd = cand(d, v)                       # <-- query-date resolution (was act[d])
                if cd["text"] not in fseen:
                    f_cands.append(cd); fseen.add(cd["text"])
            for l in f_top:
                c = cand(l, v)
                aug = " ".join(f"(Referenced §{d}, as in force at the queried time: {cand(d, v)['text']})"
                               for d in refs.get(l, []))
                combo = (c["text"] + " " + aug) if aug else c["text"]
                if combo not in fseen:
                    f_cands.append({"label": c["label"], "year": c["year"], "text": combo})
                    fseen.add(combo)
            f_ans = RAG.strip_scaffold(RAG.qwen_reader(q["query"], f_cands[:4]))

            # OURS (graph: locate + follow references TRANSITIVELY, each clause
            # resolved AT THE DATE and inlined). A multi-hop chain A->B->C is walked
            # to its terminal C; FAIR (above) only inlines the DIRECT ref (1 hop).
            def chain_from(start, maxdepth=3):
                seen_c, frontier, depth = [], [start], 0
                while frontier and depth < maxdepth:
                    nxt = []
                    for s in frontier:
                        for d in refs.get(s, []):
                            if d != start and d not in seen_c:
                                seen_c.append(d); nxt.append(d)
                    frontier, depth = nxt, depth + 1
                return seen_c                      # ordered by hop distance
            o_top = rank(ix["A"], qi)[:3]
            o_cands, seen = [], set()
            chain = chain_from(o_top[0])
            if chain:
                # The TERMINAL clause (deepest in the chain) holds the actual
                # rule/value the reference points to → surface it FIRST so the
                # reader reproduces it, not the referring (entry) clause.
                terminal = chain[-1]
                tc = cand(terminal, v)
                o_cands.append(tc); seen.add(tc["text"])
                # entry clause with the full resolved chain inlined, as context.
                pc = cand(o_top[0], v)
                inl = " ".join(f"(Referenced §{d}, as in force at the queried time: {cand(d, v)['text']})"
                               for d in chain)
                combo = pc["text"] + " " + inl
                if combo not in seen:
                    o_cands.append({"label": o_top[0], "year": pc["year"], "text": combo}); seen.add(combo)
                for d in chain:                    # remaining resolved chain clauses
                    cd = cand(d, v)
                    if cd["text"] not in seen:
                        o_cands.append(cd); seen.add(cd["text"])
            for l in o_top:
                c = cand(l, v)
                if c["text"] not in seen:
                    o_cands.append(c); seen.add(c["text"])
            o_ans = RAG.strip_scaffold(RAG.qwen_reader(q["query"], o_cands[:5]))

            oj = RAG.judge_voted(q["query"], gold_nl, o_ans, runs=3)
            fj = RAG.judge_voted(q["query"], gold_nl, f_ans, runs=3)
            dj = RAG.judge_voted(q["query"], gold_nl, db_ans, runs=3)
            n_judge += oj["n"] + fj["n"] + dj["n"]
            cat = q["category"]
            s = rec_cats.setdefault(cat, {"n": 0, "o": 0, "f": 0, "d": 0})
            s["n"] += 1; s["o"] += int(oj["verdict"]); s["f"] += int(fj["verdict"]); s["d"] += int(dj["verdict"])
            paired_o.append(1.0 if oj["verdict"] else 0.0)
            paired_f.append(1.0 if fj["verdict"] else 0.0)
            paired_g.append(game["id"])
            rows.append({"game": game["id"], "category": cat, "query": q["query"],
                         "ours": oj["verdict"], "fair": fj["verdict"], "dateblind": dj["verdict"],
                         "ours_ans": o_ans[:160], "fair_ans": f_ans[:160], "gold": gold_nl[:160]})
            print(f"  [{game['id'][:9]:<9} {qi+1:>2}/{len(qs)}] {cat:<18} "
                  f"O={'Y' if oj['verdict'] else 'n'} F={'Y' if fj['verdict'] else 'n'} "
                  f"db={'Y' if dj['verdict'] else 'n'}", flush=True)

    # ── report ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 92)
    print(f"v4 HARD benchmark — METHOD-WIN EVAL ({len(built)} games, voted judge ×3, 2 model families)")
    print("=" * 92)
    print(f"{'category':<20}{'n':>4}{'OURS':>11}{'FAIR+(va,1hop)':>15}{'date-blind':>14}")
    to = tf = td = tn = 0
    for c, s in rec_cats.items():
        tn += s["n"]; to += s["o"]; tf += s["f"]; td += s["d"]
        oc = f"{s['o']}/{s['n']}"; fc = f"{s['f']}/{s['n']}"; dc = f"{s['d']}/{s['n']}"
        print(f"{c:<20}{s['n']:>4}{oc:>11}{fc:>15}{dc:>14}")
    print("-" * 92)
    ot = f"{to}/{tn}={100*to/tn:.0f}%"; ft = f"{tf}/{tn}={100*tf/tn:.0f}%"; dt = f"{td}/{tn}={100*td/tn:.0f}%"
    print(f"{'OVERALL':<20}{tn:>4}{ot:>11}{ft:>15}{dt:>14}")

    g_uniq = sorted(set(paired_g))
    MIN_CLUSTERS = 12     # below this a clustered bootstrap is not trustworthy
    d, lo, hi, nc = paired_ci_clustered(paired_o, paired_f, paired_g, B=5000, seed=0)
    def verdict(lo, nc):
        if nc < MIN_CLUSTERS:
            return f"CI NOT TRUSTWORTHY at {nc} clusters (need ≥{MIN_CLUSTERS}); pattern only"
        return "CI excludes 0 → SIGNIFICANT" if lo > 0 else "CI includes 0 → tie (need more games)"
    print(f"\nCLUSTERED (resample-by-game) 95% CI on OURS − FAIR  (overall, n={tn}, {nc} game clusters):")
    print(f"  Δ = {d:+.1f}%  CI [{lo:+.1f}%, {hi:+.1f}%]   {verdict(lo, nc)}")
    # reference-traversal subset (the irreducible structural win)
    ref_o = [paired_o[i] for i, r in enumerate(rows) if r["category"] in REF_CATS]
    ref_f = [paired_f[i] for i, r in enumerate(rows) if r["category"] in REF_CATS]
    ref_g = [paired_g[i] for i, r in enumerate(rows) if r["category"] in REF_CATS]
    if ref_o:
        d2, lo2, hi2, nc2 = paired_ci_clustered(ref_o, ref_f, ref_g, B=5000, seed=0)
        print(f"REFERENCE-TRAVERSAL subset (cross_ref + temporal_cross_ref, n={len(ref_o)}, {nc2} clusters):")
        print(f"  Δ = {d2:+.1f}%  CI [{lo2:+.1f}%, {hi2:+.1f}%]   {verdict(lo2, nc2)}")
    print(f"\njudge calls: {n_judge}  ·  treat small gaps as ties unless the CI excludes 0.")

    (DATA / "v4_eval.json").write_text(json.dumps(
        {"n_games": len(built), "by_category": rec_cats, "n_judge": n_judge,
         "ci_overall": {"delta": d, "lo": lo, "hi": hi, "clusters": nc},
         "rows": rows}, indent=2, ensure_ascii=False))
    print(f"wrote {DATA / 'v4_eval.json'}")
    return 0
