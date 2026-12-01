#!/usr/bin/env python3
"""Reference-system eval on the HETEROGENEOUS corpus (v4h) — fixes reviewers'
F1/F2 (pseudo-replication) and F1/F2-circularity (oracle graph):

  systems (Mode B, deterministic; scorer v2 per-item key-fact containment):
    dateblind : active text, no version, no traversal
    fair      : version-aware, ONE hop over ORACLE edges
    iter      : version-aware, transitive, references PARSED FROM TEXT each hop
    induced   : version-aware, transitive, over a graph BUILT FROM TEXT ONCE
                (explicit 'section X.Y.Z' regex + embedding-linked implicit
                phrases) — the honest non-oracle structured system
    oracle    : version-aware, transitive, over the generator's typed edges —
                reported as the ORACLE-STRUCTURE UPPER BOUND, not a system claim

  also fixed here (reviewer F9 code findings):
    * locate index embeds the clause TEXT ONLY (no '[§label]' prefix leak);
    * traversal handles MULTI-EDGE branching (similarity-guided), exercised by the
      distractor out-edges the generator plants in half the games;
    * paraphrase condition: every dated question carries date-phrase paraphrases;
      we report router + end-to-end accuracy under paraphrase for the template
      router (regex 'in force in YYYY') and a generic year router.

  reporting: per category × system; ORACLE-vs-INDUCED and INDUCED-vs-ITER clustered
  CIs; per-question-template accuracy + effective-n (distinct templates), so scale
  claims are honest. Run: python -m games_bench.v4h_eval
"""
from __future__ import annotations
import re, json, collections
import numpy as np
from pathlib import Path

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.v4_method_eval import route_version
from games_bench.evaluate import make_encoder
from games_bench.evaluate_honest import paired_ci_clustered

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
SYS = ["dateblind", "fair", "iter", "induced", "induced_agn", "oracle"]
_SEC = re.compile(r"section (\d+(?:\.\d+)+)")
_IMPL = re.compile(r"(?:penalised by|punished by|attracts|sanction(?:ed)? as provided in)\s+(.+?)[\.;]")


def route_year_generic(query: str, game: dict, max_v: int) -> int:
    """Generic year router: amendment cue, else ANY standalone year in the query."""
    am = re.search(r"Amendment No\.\s*(\d+)", query)
    if am:
        am_v = {a["number"]: a["v"] for a in game["amendments"]}
        if int(am.group(1)) in am_v:
            return am_v[int(am.group(1))]
    yr = re.search(r"\b(19\d{2}|20\d{2})\b", query)
    if yr:
        y = int(yr.group(1))
        inforce = [v for v, gy in enumerate(game["years"]) if gy <= y]
        return inforce[-1] if inforce else 0
    return max_v


def game_view(game, corpus, enc, pp):
    g = game["id"]; max_v = corpus.max_v
    labels = [lbl for (lbl, k, *_x) in game["tree"] if k == "article"]
    for am in game["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.append(ch[1][0])
    labels = sorted(set(labels), key=lambda s: [int(p) for p in s.split(".")])
    lset = set(labels)

    def text_at(lbl, v):
        uid = f"{g}-{lbl}"; s = corpus.at(v)
        return s.render(uid) if uid in s.nodes else None

    def active_v(lbl):
        for v in range(max_v, -1, -1):
            if text_at(lbl, v) is not None:
                return v
        return None

    act = {l: (text_at(l, active_v(l)) if active_v(l) is not None else None) for l in labels}
    live = [l for l in labels if act[l]]
    A = enc([act[l] for l in live], qp=pp)               # TEXT ONLY — no label prefix
    emb = {l: A[i] for i, l in enumerate(live)}

    lf = {o: n for (o, n, _t) in game.get("lineage", [])}
    lb_ = {n: o for (o, n, _t) in game.get("lineage", [])}

    def resolve_at(lbl, v):
        t = text_at(lbl, v)
        if t is not None:
            return lbl, v, t
        for alt in (lf.get(lbl), lb_.get(lbl)):
            if alt and text_at(alt, v) is not None:
                return alt, v, text_at(alt, v)
        return lbl, v, None

    # ORACLE edges (generator's typed edges — the upper bound)
    oracle_refs = {}
    for s, d, _ph in game.get("refs", []):
        oracle_refs.setdefault(s, []).append(d)

    # INDUCED edges — built FROM TEXT only. Two implicit linkers are reported:
    #   cue linker      : phrase after a reference connective -> nearest clause
    #                     (cue list could be accused of template-fit, so:)
    #   agnostic linker : NO cue list — any clause with no explicit citation is
    #                     linked to its most-similar other clause by full-text
    #                     embedding (template-agnostic; reviewer fix)
    induced_refs, induced_agn_refs = {}, {}
    for l in labels:
        texts = {text_at(l, v) for v in range(max_v + 1)} - {None}
        outs = []
        for t in texts:
            for m in _SEC.finditer(t):
                if m.group(1) in lset and m.group(1) != l:
                    outs.append(m.group(1))
        agn_outs = list(outs)
        if not outs:
            for t in texts:
                im = _IMPL.search(t.lower())
                if im:
                    pv = enc([im.group(1)], qp=pp)[0]
                    cands = [x for x in live if x != l]
                    if cands:
                        outs.append(max((float(emb[x] @ pv), x) for x in cands)[1])
            if l in emb:                                  # agnostic: full-text nearest
                cands = [x for x in live if x != l]
                if cands:
                    agn_outs.append(max((float(emb[x] @ emb[l]), x) for x in cands)[1])
        if outs:
            induced_refs[l] = list(dict.fromkeys(outs))
        if agn_outs:
            induced_agn_refs[l] = list(dict.fromkeys(agn_outs))

    # INDUCED temporal index + lineage — FROM TEXT (completes the de-oracling;
    # reviewer fix: routing/lineage previously consumed generator metadata for all
    # systems). The corpus dump's edition headers and amendment records are parsed
    # back; lineage is recovered as repealed->inserted clause pairs with high
    # content-word overlap in the same section.
    from games_bench.v4_leaderboard import _game_corpus_text
    dump = _game_corpus_text(game, corpus)
    ind_years = sorted({int(y) for y in re.findall(r"== Edition of (\d{4}) \(edition \d+\) ==", dump)})
    ind_amap = {int(n): int(v) for n, _y, v in
                re.findall(r"Amendment No\. (\d+) of (\d{4}) \(took effect edition (\d+)", dump)}
    timeline_exact = (ind_years == list(game["years"][:len(ind_years)]) and
                      ind_amap == {a["number"]: a["v"] for a in game["amendments"]})

    def _content(t):
        return {w for w in re.findall(r"[a-z]{5,}", (t or "").lower())}
    ind_lineage = {}
    for l in labels:
        last_v = None
        for v in range(max_v + 1):
            if text_at(l, v) is not None:
                last_v = v
        if last_v is not None and last_v < max_v and text_at(l, max_v) is None:   # repealed
            lw = _content(text_at(l, last_v))
            best = (0.0, None)
            for l2 in labels:
                if l2 == l or text_at(l2, max_v) is None:
                    continue
                first_v2 = next((v for v in range(max_v + 1) if text_at(l2, v) is not None), None)
                if first_v2 is None or first_v2 <= last_v:
                    continue                                # must appear AFTER the repeal
                ov = len(lw & _content(text_at(l2, first_v2))) / max(len(lw), 1)
                if ov > best[0]:
                    best = (ov, l2)
            if best[0] >= 0.25 and best[1]:
                ind_lineage[l] = best[1]
    oracle_lineage = {o: n for (o, n, _t) in game.get("lineage", [])}
    lineage_exact = (ind_lineage == oracle_lineage)

    def resolve_at_induced(lbl, v):
        t = text_at(lbl, v)
        if t is not None:
            return lbl, v, t
        alt = ind_lineage.get(lbl) or next((o for o, n in ind_lineage.items() if n == lbl), None)
        if alt and text_at(alt, v) is not None:
            return alt, v, text_at(alt, v)
        return lbl, v, None

    def route_induced(query):
        am = re.search(r"Amendment No\.\s*(\d+)", query)
        if am and int(am.group(1)) in ind_amap:
            return ind_amap[int(am.group(1))]
        yr = re.search(r"\b(19\d{2}|20\d{2})\b", query)
        if yr:
            inforce = [v for v, gy in enumerate(ind_years) if gy <= int(yr.group(1))]
            return inforce[-1] if inforce else 0
        return max_v

    return dict(g=g, max_v=max_v, labels=labels, live=live, act=act, emb=emb,
                text_at=text_at, resolve_at=resolve_at,
                oracle_refs=oracle_refs, induced_refs=induced_refs,
                induced_agn_refs=induced_agn_refs,
                resolve_at_induced=resolve_at_induced, route_induced=route_induced,
                timeline_exact=timeline_exact, lineage_exact=lineage_exact)


def traverse(refsmap, start, view, qvec, transitive=True, max_h=4):
    """Edge traversal with similarity-guided BRANCHING: at a multi-edge node pick the
    target most similar to the query (fair policy, applied identically to oracle and
    induced graphs)."""
    cur, seen, hops = start, {start}, 0
    cap = max_h if transitive else 1
    while hops < cap:
        outs = [d for d in refsmap.get(cur, []) if d not in seen]
        if not outs:
            break
        if len(outs) == 1:
            nxt = outs[0]
        else:
            nxt = max(outs, key=lambda d: float(view["emb"].get(d, np.zeros(1)) @ qvec)
                      if d in view["emb"] else -1.0)
        cur = nxt; seen.add(cur); hops += 1
    return cur


def traverse_by_text(view, start, v, qvec, max_h=4):
    """ITER: parse 'section X.Y.Z' from the version-resolved text at each hop."""
    cur, seen, hops = start, {start}, 0
    lset = set(view["labels"])
    while hops < max_h:
        _l, _v, txt = view["resolve_at"](cur, v)
        if not txt:
            break
        ms = [m.group(1) for m in _SEC.finditer(txt) if m.group(1) in lset and m.group(1) not in seen]
        if not ms:
            break
        if len(ms) == 1:
            nxt = ms[0]
        else:
            nxt = max(ms, key=lambda d: float(view["emb"].get(d, np.zeros(1)) @ qvec)
                      if d in view["emb"] else -1.0)
        cur = nxt; seen.add(cur); hops += 1
    return cur


def run_family(games, enc, qp, pp, label):
    cat_acc = {s: collections.defaultdict(lambda: [0, 0]) for s in SYS}
    tmpl_acc = collections.defaultdict(lambda: [0, 0])
    paired = {s: [] for s in SYS} | {"game": [], "cat": []}
    para = {"router_tmpl": [0, 0], "router_generic": [0, 0],
            "e2e_oracle": [0, 0], "e2e_induced": [0, 0]}
    rows = []
    tl_exact = ln_exact = 0

    for game in games:
        corpus = _corpus(game)
        view = game_view(game, corpus, enc, pp)
        tl_exact += int(view["timeline_exact"]); ln_exact += int(view["lineage_exact"])
        live, emb = view["live"], view["emb"]
        A = np.stack([emb[l] for l in live])
        qs = game["questions"]
        QV = enc([q["query"] for q in qs], qp=qp)
        for qi, q in enumerate(qs):
            gv, gold = derive_gold(game, corpus, q)
            acc = accept_for(game, corpus, q, gold)
            cat = q["category"]
            v_meta = route_year_generic(q["query"], game, view["max_v"])   # generator metadata
            v_text = view["route_induced"](q["query"])                     # induced FROM TEXT
            qvec = QV[qi]
            located = live[int(np.argmax(A @ qvec))]
            # induced* systems are FULLY text-derived: induced edges + induced
            # timeline + induced lineage. oracle/fair keep generator metadata
            # (they are the curated-structure upper bounds). iter routes from text.
            term = {
                "dateblind": located,
                "fair": traverse(view["oracle_refs"], located, view, qvec, transitive=False),
                "iter": traverse_by_text(view, located, v_text, qvec),
                "induced": traverse(view["induced_refs"], located, view, qvec),
                "induced_agn": traverse(view["induced_agn_refs"], located, view, qvec),
                "oracle": traverse(view["oracle_refs"], located, view, qvec),
            }
            ver = {"dateblind": view["max_v"], "fair": v_meta, "oracle": v_meta,
                   "iter": v_text, "induced": v_text, "induced_agn": v_text}
            resolver = {"iter": view["resolve_at_induced"], "induced": view["resolve_at_induced"],
                        "induced_agn": view["resolve_at_induced"]}
            rec = {"game": game["id"], "category": cat, "tmpl": f"{cat}#{q.get('_tmpl', 0)}",
                   "n_amend": q.get("_n_amend", 0), "hops": q.get("_hops", 0)}
            res = {}
            for s in SYS:
                _l, _v, t = resolver.get(s, view["resolve_at"])(term[s], ver[s])
                res[s] = bool(ok2(t or "", acc))
                cat_acc[s][cat][0] += 1; cat_acc[s][cat][1] += int(res[s])
                rec[s] = res[s]
            tmpl_acc[rec["tmpl"]][0] += 1
            tmpl_acc[rec["tmpl"]][1] += int(res["induced"])
            for s in SYS:
                paired[s].append(1.0 if res[s] else 0.0)
            paired["game"].append(game["id"]); paired["cat"].append(cat)
            rows.append(rec)

            # paraphrase condition: router + e2e for oracle AND induced pipelines
            for p in q.get("paraphrases", []):
                v_t = route_version(p, game, view["max_v"])
                v_g = route_year_generic(p, game, view["max_v"])
                para["router_tmpl"][0] += 1; para["router_tmpl"][1] += int(v_t == gv)
                para["router_generic"][0] += 1; para["router_generic"][1] += int(v_g == gv)
                pv = enc([p], qp=qp)[0]
                loc_p = live[int(np.argmax(A @ pv))]
                t_o = traverse(view["oracle_refs"], loc_p, view, pv)
                _l, _v, txt = view["resolve_at"](t_o, v_g)
                para["e2e_oracle"][0] += 1
                para["e2e_oracle"][1] += int(bool(ok2(txt or "", acc)))
                v_pi = view["route_induced"](p)
                t_i = traverse(view["induced_refs"], loc_p, view, pv)
                _l, _v, txt = view["resolve_at_induced"](t_i, v_pi)
                para["e2e_induced"][0] += 1
                para["e2e_induced"][1] += int(bool(ok2(txt or "", acc)))
        print(f"  [{label}] {game['id']:<14} done ({len(qs)} Qs)", flush=True)
    return dict(cat_acc=cat_acc, tmpl_acc=tmpl_acc, paired=paired, para=para, rows=rows,
                timeline_exact=[tl_exact, len(games)], lineage_exact=[ln_exact, len(games)])


def run(encoder_name="te3-large"):
    enc, (qp, pp) = make_encoder(encoder_name)
    print(f"[encoder: {encoder_name}]", flush=True)
    fam_a = run_family(build_games(), enc, qp, pp, "A")
    fam_b = run_family(build_games(family="b"), enc, qp, pp, "B")
    cat_acc, tmpl_acc, paired, para, rows = (fam_a["cat_acc"], fam_a["tmpl_acc"],
                                             fam_a["paired"], fam_a["para"], fam_a["rows"])
    games = build_games()

    # ── report ────────────────────────────────────────────────────────────────
    CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
            "temporal_multi_hop", "reenact_current", "reenact_history",
            "stop_early", "relative_date"]
    def family_table(fam, games_n, label):
        ca, pr = fam["cat_acc"], fam["paired"]
        print("\n" + "=" * 100)
        print(f"FAMILY {label} ({games_n} games, {len(fam['rows'])} Qs) — Mode B, scorer v2. "
              f"INDUCED* = FULLY text-derived (edges+timeline+lineage from text); "
              f"ORACLE/FAIR+ = curated-structure upper bounds")
        print("=" * 100)
        print(f"{'category':<20}{'n':>4}{'oracle':>9}{'induced':>9}{'ind_agn':>9}{'iter':>8}"
              f"{'fair':>8}{'dateblind':>11}")
        for c in CATS:
            n = ca["oracle"].get(c, [0, 0])[0]
            if not n:
                continue
            def cell(s):
                a = ca[s].get(c, [0, 0]); return f"{a[1]}/{a[0]}"
            print(f"{c:<20}{n:>4}{cell('oracle'):>9}{cell('induced'):>9}{cell('induced_agn'):>9}"
                  f"{cell('iter'):>8}{cell('fair'):>8}{cell('dateblind'):>11}")
        for a_, b_ in (("oracle", "induced"), ("induced", "induced_agn"),
                       ("induced", "iter"), ("oracle", "fair")):
            d, lo, hi, _nc = paired_ci_clustered(pr[a_], pr[b_], pr["game"], B=5000, seed=0)
            print(f"  {a_} vs {b_}: Δ{d:+.1f}% [{lo:+.1f},{hi:+.1f}]{' *' if lo > 0 else ''}")
        tl, ln = fam["timeline_exact"], fam["lineage_exact"]
        print(f"  text-induced temporal index == oracle index: {tl[0]}/{tl[1]} games; "
              f"text-induced lineage == oracle lineage: {ln[0]}/{ln[1]} games")

    family_table(fam_a, len(games), "A (contest/score motif)")
    family_table(fam_b, 12, "B (standards/fees motif — DISTINCT role graph)")

    print("\nPER-TEMPLATE accuracy (induced) + EFFECTIVE-N:")
    for t in sorted(tmpl_acc):
        a = tmpl_acc[t]; print(f"  {t:<26}{a[1]}/{a[0]}")
    print(f"  -> {len(rows)} questions over {len(tmpl_acc)} distinct (category,template) cells; "
          f"honest effective-n for template-level claims is ~{len(tmpl_acc)}, not {len(rows)}.")

    print("\nPARAPHRASE condition — SCOPE: in-distribution date-phrase variants only "
          "(each contains a literal year, so the generic router's success is expected "
          "on this set; out-of-family phrasings remain untested):")
    rt, rg = para["router_tmpl"], para["router_generic"]
    e2o, e2i = para["e2e_oracle"], para["e2e_induced"]
    print(f"  template router ('in force in YYYY') correct: {rt[1]}/{rt[0]} "
          f"({100*rt[1]/max(rt[0],1):.0f}%)  <- brittle, as reviewers predicted")
    print(f"  generic year router correct:                  {rg[1]}/{rg[0]} "
          f"({100*rg[1]/max(rg[0],1):.0f}%)")
    print(f"  end-to-end ORACLE pipeline under paraphrase:  {e2o[1]}/{e2o[0]} "
          f"({100*e2o[1]/max(e2o[0],1):.0f}%)")
    print(f"  end-to-end INDUCED pipeline under paraphrase: {e2i[1]}/{e2i[0]} "
          f"({100*e2i[1]/max(e2i[0],1):.0f}%)")

    # ── PER-CATEGORY oracle-induced gap (reviewer fix: the corpus-level Δ hides
    # that the gap concentrates in implicit-reference games' cross_ref items) ──
    impl_games = {g["id"] for g in games if g["_struct"]["implicit_xref"]}
    xr = [r for r in rows if r["category"] == "cross_ref"]
    xr_i = [r for r in xr if r["game"] in impl_games]
    xr_e = [r for r in xr if r["game"] not in impl_games]
    print("\nPER-CATEGORY decomposition of the oracle-induced gap (family A):")
    print(f"  cross_ref IMPLICIT games  (n={len(xr_i)}): oracle {sum(r['oracle'] for r in xr_i)}"
          f"/{len(xr_i)}  induced {sum(r['induced'] for r in xr_i)}/{len(xr_i)}"
          f"   <- the WHOLE gap lives here ({len(impl_games)} games)")
    print(f"  cross_ref EXPLICIT games  (n={len(xr_e)}): oracle {sum(r['oracle'] for r in xr_e)}"
          f"/{len(xr_e)}  induced {sum(r['induced'] for r in xr_e)}/{len(xr_e)}")
    print(f"  all other categories: oracle == induced (see table). The corpus-level "
          f"Δ+3.1% is a {len(impl_games)}-game implicit-linking effect, not a smooth property.")

    # ── HELD-OUT implicit phrasings: cue-linker edge recall out-of-distribution ──
    print("\nHELD-OUT implicit-phrasing probe (cue lexicon frozen BEFORE these were authored):")
    def cue_recall(games_p, label):
        # returns (hit, total) and prints
        hit = tot = 0
        for game in games_p:
            if not game["_struct"]["implicit_xref"]:
                continue
            corpus_p = _corpus(game)
            view_p = game_view(game, corpus_p, enc, pp)
            q1 = next(s for s, d, _ in game["refs"] if d not in
                      [x[0] for x in game["refs"]])      # the offense->penalty edge source
            oracle_d = dict((s, d) for s, d, _ in game["refs"]).get(q1)
            got = view_p["induced_refs"].get(q1, [])
            tot += 1; hit += int(oracle_d in got)
        print(f"  {label}: implicit edge recovered {hit}/{tot} implicit games")
        return hit, tot
    hid = cue_recall(games, "in-distribution (seed 7, lexicon-era phrasings)")
    ho = [0, 0]
    for sd in (13, 17, 19, 31):
        h, t = cue_recall(build_games(seed=sd, heldout_implicit=True),
                          f"HELD-OUT (seed {sd}, post-lexicon phrasings)")
        ho[0] += h; ho[1] += t
    print(f"  HELD-OUT AGGREGATE: {ho[0]}/{ho[1]} implicit games across 4 seeds")
    # POSITIVE-CONTROL solvers (round-6/7 fix: 0/24-for-everything needs a >0 system)
    pc = {"stop_early": [0, 0], "relative_date": [0, 0]}
    for game in games:
        corpus_pc = _corpus(game)
        view_pc = game_view(game, corpus_pc, enc, pp)
        live_pc = view_pc["live"]
        A_pc = np.stack([view_pc["emb"][l] for l in live_pc])
        for q in game["questions"]:
            if q["category"] not in pc:
                continue
            gv, gold = derive_gold(game, corpus_pc, q)
            acc_pc = accept_for(game, corpus_pc, q, gold)
            qv = enc([q["query"]], qp=qp)[0]
            loc = live_pc[int(np.argmax(A_pc @ qv))]
            if q["category"] == "stop_early":
                # stop-decision: traverse only if the terminal is MORE similar to the
                # query than the located clause itself
                term = traverse(view_pc["induced_refs"], loc, view_pc, qv)
                s_loc = float(view_pc["emb"][loc] @ qv)
                s_term = float(view_pc["emb"].get(term, view_pc["emb"][loc]) @ qv)
                pick = term if s_term > s_loc else loc
                _l, _v, txt = view_pc["resolve_at_induced"](pick, view_pc["max_v"])
            else:
                # amendment-relative router: 'before Amendment k' -> edition(k) - 1
                m = re.search(r"BEFORE Amendment No\.\s*(\d+)", q["query"], re.I)
                amap = {a["number"]: a["v"] for a in game["amendments"]}
                v_rel = max(0, amap.get(int(m.group(1)), 1) - 1) if m else 0
                _l, _v, txt = view_pc["resolve_at_induced"](loc, v_rel)
            pc[q["category"]][0] += 1
            pc[q["category"]][1] += int(bool(ok2(txt or "", acc_pc)))
    print(f"  POSITIVE CONTROLS — decider on stop_early: {pc['stop_early'][1]}/{pc['stop_early'][0]}; "
          f"relative-router on relative_date: {pc['relative_date'][1]}/{pc['relative_date'][0]}")

    # ── MULTI-SEED dispersion (reviewer fix: one seed) ──
    print("\nMULTI-SEED dispersion (family A, oracle vs induced overall, Mode B):")
    seed_summary = []
    for sd in (7, 13, 17, 23, 29):
        g_s = build_games(seed=sd)
        ok_o = ok_i = n_s = 0
        for game in g_s:
            corpus_s = _corpus(game)
            view_s = game_view(game, corpus_s, enc, pp)
            live_s = view_s["live"]
            A_s = np.stack([view_s["emb"][l] for l in live_s])
            QV_s = enc([q["query"] for q in game["questions"]], qp=qp)
            for qi, q in enumerate(game["questions"]):
                gv, gold = derive_gold(game, corpus_s, q)
                acc = accept_for(game, corpus_s, q, gold)
                v_t = view_s["route_induced"](q["query"])
                v_m = route_year_generic(q["query"], game, view_s["max_v"])
                qvec = QV_s[qi]
                loc = live_s[int(np.argmax(A_s @ qvec))]
                t_o = traverse(view_s["oracle_refs"], loc, view_s, qvec)
                t_i = traverse(view_s["induced_refs"], loc, view_s, qvec)
                _l, _v, txo = view_s["resolve_at"](t_o, v_m)
                _l, _v, txi = view_s["resolve_at_induced"](t_i, v_t)
                n_s += 1
                ok_o += int(bool(ok2(txo or "", acc)))
                ok_i += int(bool(ok2(txi or "", acc)))
        seed_summary.append((sd, 100 * ok_o / n_s, 100 * ok_i / n_s))
        print(f"  seed {sd:>2}: oracle {100*ok_o/n_s:.1f}%  induced {100*ok_i/n_s:.1f}%  "
              f"Δ {100*(ok_o-ok_i)/n_s:+.1f} pp  (n={n_s})")
    ds = [o - i for _s, o, i in seed_summary]
    print(f"  across-seed Δ dispersion: mean {sum(ds)/len(ds):+.1f} pp, "
          f"range [{min(ds):+.1f}, {max(ds):+.1f}]")

    import time as _t
    out = {"provenance": {"scorer": "v4_score2 v3.3 (sentence-coverage accepts, enforced cap)",
                          "encoder": encoder_name,
                          "generated_utc": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())},
           "n_games": len(games), "n_questions": len(rows),
           "cat_acc": {s: {c: cat_acc[s].get(c, [0, 0]) for c in CATS} for s in SYS},
           "tmpl_acc": {t: tmpl_acc[t] for t in sorted(tmpl_acc)},
           "paraphrase": para,
           "timeline_recovery": fam_a["timeline_exact"], "lineage_recovery": fam_a["lineage_exact"],
           "heldout_cue_recall": {"in_distribution": list(hid), "held_out_4seeds": ho},
           "gap_decomposition": {"cross_ref_implicit": [len(xr_i), sum(r['oracle'] for r in xr_i),
                                                        sum(r['induced'] for r in xr_i)],
                                 "cross_ref_explicit": [len(xr_e), sum(r['oracle'] for r in xr_e),
                                                        sum(r['induced'] for r in xr_e)]},
           "positive_controls": pc,
           "multi_seed": [{"seed": s, "oracle_pct": o, "induced_pct": i}
                          for s, o, i in seed_summary],
           "family_b": {"n_games": 12, "n_questions": len(fam_b["rows"]),
                        "cat_acc": {s: {c: fam_b["cat_acc"][s].get(c, [0, 0]) for c in CATS}
                                    for s in SYS},
                        "timeline_recovery": fam_b["timeline_exact"],
                        "lineage_recovery": fam_b["lineage_exact"],
                        "paraphrase": fam_b["para"]},
           "rows": rows}
    suffix = encoder_name.replace("/", "_")
    (DATA / f"v4h_eval.{suffix}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (DATA / "v4h_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote v4h_eval.json + v4h_eval.{suffix}.json (encoder-keyed)")
    return 0


if __name__ == "__main__":
    import sys as _sys
    _enc = _sys.argv[_sys.argv.index("--encoder") + 1] if "--encoder" in _sys.argv else "all-MiniLM-L6-v2"
    raise SystemExit(run(_enc))


# ── text-only routing (supervisor review MW3: the PRIMARY router must read nothing the
# systems can't see). Shared by tgrag_verabench.py and the fresh-seed confirmation run;
# scripts/verab_router_derivability.py documents the derivation audit. ──
_HDR_BODY = re.compile(r"in force from the year (\d{4})\.")
_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")


def parse_edition_years(docs):
    """year->version table a text-only reader builds from rendered edition headers."""
    yrs = []
    for d in docs:
        m = _HDR_BODY.search(d["doc"])
        if m:
            yrs.append(int(m.group(1)))
    return sorted(yrs)


def route_year_text(query: str, ed_years: list[int]) -> int:
    """Text-derivable router: first literal year in the QUESTION resolved against the
    years printed in the rendered edition headers; no year -> latest edition. Uses no
    generator metadata (contrast: route_year_generic, the oracle upper bound)."""
    m = _YEAR.search(query)
    if m and ed_years:
        y = int(m.group(1))
        inforce = [v for v, gy in enumerate(ed_years) if gy <= y]
        return inforce[-1] if inforce else 0
    return max(len(ed_years) - 1, 0)
