#!/usr/bin/env python3
"""Router-driven, GRAPH-GROUNDED answerer — v4 method + honest eval.

Design: docs/superpowers/specs/2026-06-10-graph-grounded-answerer-design.md

The diagnosed failure was the ANSWER step: the free-form reader, given a candidate
pile, reproduced the lexically-matching POINTER clause instead of the resolved
referenced value. Fix: separate LOCATE from RESOLVE — locate the topic clause, then
TRAVERSE reference edges (transitively for OURS, 1 hop for FAIR+) to the substantive
TERMINAL clause resolved at the query version, and answer FROM that terminal.

Three systems × two answer modes, all scored by the DETERMINISTIC metric (primary):
  systems: date-blind (active, no version, no traversal)
           FAIR+    (version-aware, 1-hop reference resolution, same answerer)
           OURS     (version-aware, TRANSITIVE traversal + lineage, same answerer)
  modes:   B  the answer IS the resolved terminal clause text (no LLM; reproducible)
           A  Qwen answers using ONLY the resolved terminal clause (LLM-grounded)

The router / locate index / answerer are IDENTICAL across systems; only the resolver
traversal differs. So OURS can only beat FAIR+ where traversal depth matters
(temporal_multi_hop ≥2 hops, lineage). Run:
  python -m games_bench.v4_method_eval            # Mode B only (fast, deterministic)
  python -m games_bench.v4_method_eval --with-A    # also Mode A (LLM, slower)
"""
from __future__ import annotations
import re, sys, json, collections
from pathlib import Path
import numpy as np

from games_bench.v4_games import GAMES, _corpus, derive_gold
from games_bench.v4_score2 import accept_for, ok2     # scorer v2: per-item key-fact containment
from games_bench.evaluate import make_encoder
from games_bench.evaluate_honest import paired_ci_clustered

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
REF_CATS = {"cross_ref", "temporal_cross_ref", "temporal_multi_hop"}


# ── Router: parse the VERSION selector from the query (never the gold) ───────
def route_version(query: str, game: dict, max_v: int) -> int:
    """Amendment number → its effect edition; else 'in force in YEAR' → that
    edition; else active. Reads only the query text."""
    am = re.search(r"Amendment No\.\s*(\d+)", query)
    if am:
        amno = int(am.group(1))
        am_v = {a["number"]: a["v"] for a in game["amendments"]}
        if amno in am_v:
            return am_v[amno]
    yr = re.search(r"in force in (\d{4})", query)
    if yr:
        y = int(yr.group(1))
        inforce = [v for v, gy in enumerate(game["years"]) if gy <= y]
        return inforce[-1] if inforce else 0
    return max_v


# ── per-game graph view (active locate index + refs + lineage + resolver) ────
def _game_view(game, corpus, enc, pp):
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
    A = enc([act[l] for l in live], qp=pp)    # locate index: clause TEXT ONLY (no label cue)

    def resolve_at(label, v):
        """Terminal clause text in force at edition v, with lineage fallback."""
        t = text_at(label, v)
        if t is not None:
            return label, v, t
        for alt in (lf.get(label), lb.get(label)):
            if alt and text_at(alt, v) is not None:
                return alt, v, text_at(alt, v)
        return label, v, None

    def traverse(located, transitive):
        """Follow reference EDGES (explicit graph) from the located clause to the
        substantive TERMINAL. OURS: transitive (to a clause with no outgoing ref).
        FAIR+: a single hop, then stop (lands on the intermediate pointer)."""
        cur, seen, hops = located, {located}, 0
        max_h = 99 if transitive else 1
        while refs.get(cur) and hops < max_h:
            nxt = refs[cur][0]
            if nxt in seen:
                break
            cur, hops = nxt, hops + 1
            seen.add(cur)
        return cur

    _sec_re = re.compile(r"section (\d+\.\d+\.\d+)")

    def traverse_by_text(located, v):
        """ITERATIVE retriever baseline (no explicit graph edges): at each hop,
        PARSE a 'section X.Y.Z' mention out of the current clause's text resolved
        at v, and look that clause up. This is what a version-aware agentic /
        self-ask retriever does — it follows references by reading them, not via
        typed edges. Works when references are explicit in text."""
        cur, seen, hops = located, {located}, 0
        while hops < 3:
            _l, _vv, txt = resolve_at(cur, v)
            if not txt:
                break
            m = _sec_re.search(txt)
            if not m:
                break
            nxt = m.group(1)
            if nxt == cur or nxt in seen or nxt not in set(labels):
                break
            cur, hops = nxt, hops + 1
            seen.add(cur)
        return cur

    return dict(g=g, max_v=max_v, live=live, act=act, A=A, refs=refs,
                resolve_at=resolve_at, traverse=traverse, traverse_by_text=traverse_by_text)


def run(with_A: bool):
    enc, (qp, pp) = make_encoder("te3-large")
    SYS = ["dateblind", "fair", "iter", "ours"]
    MODES = ["B"] + (["A"] if with_A else [])
    if with_A:
        from games_bench.v3_rag import qwen_reader, strip_scaffold

    # per (mode, system, category): [n, correct]; plus paired arrays for CI
    cat_acc = {m: {s: collections.defaultdict(lambda: [0, 0]) for s in SYS} for m in MODES}
    paired = {m: {"ours": [], "fair": [], "iter": [], "game": [], "cat": []} for m in MODES}
    rows = []

    for game in GAMES:
        corpus = _corpus(game)
        view = _game_view(game, corpus, enc, pp)
        live, A = view["live"], view["A"]
        qs = game["questions"]
        QV = enc([q["query"] for q in qs], qp=qp)

        for qi, q in enumerate(qs):
            gv, gold = derive_gold(game, corpus, q)
            acc = accept_for(game, corpus, q, gold)        # per-item accept (scorer v2)
            cat = q["category"]
            v = route_version(q["query"], game, view["max_v"])
            sims = A @ QV[qi]
            located = live[int(np.argmax(sims))]

            # terminal clause per system (only the traversal differs)
            term = {
                "dateblind": located,                       # no traversal
                "fair": view["traverse"](located, transitive=False),       # 1-hop, explicit edges
                "iter": view["traverse_by_text"](located, v),              # transitive, TEXT-PARSED refs
                "ours": view["traverse"](located, transitive=True),        # transitive, explicit edges
            }
            # version per system: date-blind ignores the asked version (always active)
            ver = {"dateblind": view["max_v"], "fair": v, "iter": v, "ours": v}

            for m in MODES:
                rec = {"game": game["id"], "category": cat, "query": q["query"][:70], "mode": m}
                ans = {}
                scorable = True
                for s in SYS:
                    _lbl, _v, ttext = view["resolve_at"](term[s], ver[s])
                    ttext = ttext or "(no such rule in force)"
                    if m == "B":
                        a = ttext                              # grounded answer = terminal text
                    else:
                        a = strip_scaffold(qwen_reader(
                            q["query"], [{"label": _lbl, "year": game["years"][_v], "text": ttext}]))
                    dv = ok2(a, acc)                           # scorer v2 (per-item key fact)
                    if dv is None:
                        scorable = False
                    ans[s] = bool(dv)
                    rec[f"{s}_ok"] = bool(dv); rec[f"{s}_ans"] = a[:120]
                if scorable:                                   # only tally deterministically-scorable cats
                    for s in SYS:
                        cat_acc[m][s][cat][0] += 1; cat_acc[m][s][cat][1] += int(ans[s])
                    paired[m]["ours"].append(1.0 if ans["ours"] else 0.0)
                    paired[m]["fair"].append(1.0 if ans["fair"] else 0.0)
                    paired[m]["iter"].append(1.0 if ans["iter"] else 0.0)
                    paired[m]["game"].append(game["id"]); paired[m]["cat"].append(cat)
                rows.append(rec)
        print(f"  {game['id']:<12} done ({len(qs)} Qs)", flush=True)

    # ── report ───────────────────────────────────────────────────────────────
    CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
            "temporal_multi_hop", "reenact_current", "reenact_history"]
    for m in MODES:
        print("\n" + "=" * 92)
        print(f"MODE {m} ({'deterministic terminal' if m=='B' else 'LLM-grounded over terminal'}) "
              f"— DETERMINISTIC metric, {len(GAMES)} games")
        print("=" * 92)
        print(f"{'category':<20}{'n':>4}{'OURS':>11}{'iter(no-graph)':>16}{'FAIR+(1hop)':>13}{'date-blind':>13}")
        for c in CATS:
            n = cat_acc[m]["ours"].get(c, [0, 0])[0]
            if not n:
                continue
            def cell(s):
                a = cat_acc[m][s].get(c, [0, 0])
                return f"{a[1]}/{a[0]}" if a[0] else "-"
            print(f"{c:<20}{n:>4}{cell('ours'):>11}{cell('iter'):>16}{cell('fair'):>13}{cell('dateblind'):>13}")
        po, pf, pg, pc = (paired[m]["ours"], paired[m]["fair"], paired[m]["game"], paired[m]["cat"])
        pit = paired[m]["iter"]
        d, lo, hi, nc = paired_ci_clustered(po, pf, pg, B=5000, seed=0)
        print(f"\n  OURS vs FAIR+(1hop) overall (n={len(po)}, {nc} clusters): "
              f"Δ {d:+.1f}% [{lo:+.1f},{hi:+.1f}] -> {'SIGNIFICANT' if lo>0 else ('FAIR+ ahead' if hi<0 else 'tie')}")
        for sub in ("temporal_multi_hop", "temporal_cross_ref", "cross_ref"):
            idx = [i for i, cc in enumerate(pc) if cc == sub]
            if not idx:
                continue
            so = [po[i] for i in idx]; sf = [pf[i] for i in idx]
            si = [pit[i] for i in idx]; sg = [pg[i] for i in idx]
            d2, lo2, hi2, nc2 = paired_ci_clustered(so, sf, sg, B=5000, seed=0)
            # KEY honest test: OURS vs the iterative (text-parsing, no explicit edges) retriever
            di, loi, hii, nci = paired_ci_clustered(so, si, sg, B=5000, seed=0)
            print(f"  {sub:<20} OURS-FAIR+ Δ{d2:+.0f}% [{lo2:+.0f},{hi2:+.0f}]"
                  f"{'*' if lo2>0 else ''}  |  OURS-iter Δ{di:+.0f}% [{loi:+.0f},{hii:+.0f}]"
                  f" -> {'OURS>iter' if loi>0 else ('iter>=OURS (graph not necessary here)' if hii<=0 else 'tie')}")

    import time as _t
    out = {"provenance": {"encoder": "te3-large (cached)", "scorer": "v4_score2 v3.3",
                          "mode_a_reader": "qwen3-8B (local tunnel)",
                          "generated_utc": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())},
           "modes": MODES, "n_games": len(GAMES),
           "cat_acc": {m: {s: {c: cat_acc[m][s].get(c, [0, 0]) for c in CATS} for s in SYS} for m in MODES},
           "rows": rows}
    (DATA / "v4_method_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {DATA / 'v4_method_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run("--with-A" in sys.argv))
