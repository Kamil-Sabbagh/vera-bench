#!/usr/bin/env python3
"""Direction B: TG-RAG's ACTUAL pipeline run NATIVELY on VERA-Bench (the 'vice versa' cross-eval).

Does a published temporal-graph specialist (TG-RAG, Han et al. 2025), run on our benchmark, beat our
FAIR baseline? Per our thesis it should tie (its edge is version-awareness, which our fair baseline also
has). We render each game as per-version editions stamped with their effective YEAR (so TG-RAG's temporal
identification can resolve "in force in <year>"), build ONE graph PER GAME (matching our single-game fair
setting), and compare three systems on the SAME questions with the SAME audited scorer (v4_score2.ok2):
  * tgrag-graph : TG-RAG full pipeline (local/temporal-graph retrieval -> its generator) [deepseek + MiniLM]
  * fair-flat@5 : MiniLM top-5 within-game (version-resolved) -> deepseek reader   (our fair baseline)
  * structured  : exact target-clause at the resolved version                       (our index, ceiling)

Response-length parity (audit C3): TG-RAG's QueryParam defaults to response_type="Multiple
Paragraphs" while the scorer auto-fails answers over 300 normalized tokens and the fair baseline's
reader is hard-capped at max_tokens=80 — an asymmetry biased AGAINST TG-RAG. We now (a) pass their
native response_type knob a concise instruction (RESPONSE_TYPE below; --response-type overrides,
e.g. "Multiple Paragraphs" reproduces the old verbose setting for sensitivity), (b) unwrap local
mode's (response, retrieval_details) tuple — previously the STRINGIFIED TUPLE was scored, further
inflating TG-RAG's token counts — and (c) store every raw answer + normalized token count +
cap-hit flag per row, and report per-system cap-hit fractions, so the cap's effect is auditable.

Rows are per-question dicts carrying the game id (cluster-bootstrap 95% CIs over games, matching
sat_fair_rag_eval.py). Per-game TG-RAG graphs are cached under external_benchmarks/_tgrag_vera/
and REUSED unless --fresh (their ainsert dedupes by doc hash and returns early).

Run:  python scripts/tgrag_verabench.py --na 4 --nb 2          # 6-game subset
      python scripts/tgrag_verabench.py --na 24 --nb 12        # all 36 games
      python scripts/tgrag_verabench.py --games ashvale,ashvalestd --out games_bench/data/tgrag_verabench_SMOKE.json
Writes games_bench/data/tgrag_verabench.json (checkpointed after every game; "partial": true until
done). An interrupted run RESUMES from a compatible partial checkpoint (same games/backend/reader/
encoder/response_type): completed games are skipped, their rows reused (--no-resume or --fresh
disables). Rows dropped on API errors are COUNTED in the artifact ("dropped_rows") — per-cell n
plus these counts account for every attempted query.
"""
from __future__ import annotations
import sys, os, json, argparse, importlib.util, collections, random
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import game_view, route_year_generic, route_year_text, parse_edition_years
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2, normalize, MAX_ANSWER_TOKENS
from games_bench.evaluate import make_encoder
from games_bench.v4h_probes import ask, is_error

# reuse TG-RAG driver + fair-RAG passage assembly
_tr = importlib.util.spec_from_file_location("tr", str(REPO / "scripts" / "tgrag_run.py"))
tr = importlib.util.module_from_spec(_tr); _tr.loader.exec_module(tr)
_sfr = importlib.util.spec_from_file_location("sfr", str(REPO / "scripts" / "sat_fair_rag_eval.py"))
sfr = importlib.util.module_from_spec(_sfr); _sfr.loader.exec_module(sfr)

OUT = REPO / "games_bench" / "data" / "tgrag_verabench.json"
CATS = sfr.CATS
K = sfr.K
READER = "deepseek-chat"
# TG-RAG's own knob (QueryParam.response_type, interpolated into their answer prompt) set to the
# audit-recommended concise instruction — length parity with the baseline reader's max_tokens=80.
RESPONSE_TYPE = "a single short phrase or sentence"


def game_labels(game):
    labels = [lbl for (lbl, k, *_x) in game["tree"] if k == "article"]
    for am in game["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.append(ch[1][0])
    return sorted(set(labels), key=lambda s: [int(p) for p in s.split(".")])


def text_at(game, corpus, lbl, v):
    uid = f"{game['id']}-{lbl}"; s = corpus.at(v)
    return s.render(uid) if uid in s.nodes else None


def render_editions(game, corpus):
    """One {title, doc} per version v, stamped with its effective year (game['years'][v])."""
    labels = game_labels(game); title = game.get("title", game["id"].title()); docs = []
    for v in range(corpus.max_v + 1):
        year = game["years"][v] if v < len(game["years"]) else 2000 + v
        body = [f"Official Rules of {title}, in force from the year {year}.", ""]
        for lbl in labels:
            t = text_at(game, corpus, lbl, v)
            if t is not None:
                body.append(f"Section {lbl} (in force from {year}): {t}")
        docs.append({"title": f"{title} rules in force from {year}", "doc": "\n".join(body)})
    return docs


def make_row(system, game, q, qi, v, ans, hit):
    """Per-question row: game id for cluster-bootstrap CIs + raw answer for auditability (C3)."""
    ntok = len(normalize(ans or "").split())
    return {"system": system, "gid": game["id"], "cat": q["category"], "qid": qi,
            "query": q["query"], "target": q.get("target"), "version": v,
            "hit": int(hit), "answer": ans, "n_tokens_norm": ntok,
            "cap_hit": ntok > MAX_ANSWER_TOKENS}


def summarize(rows, systems, boot=1000, seed=0):
    """Per (system, category) accuracy + cluster-bootstrap 95% CI (resample games), as in sat_fair_rag_eval."""
    cats = [c for c in CATS if any(r["cat"] == c for r in rows)] + ["OVERALL"]
    by_game = collections.defaultdict(list)
    for r in rows:
        by_game[r["gid"]].append(r)
    gids = sorted(by_game)
    rng = random.Random(seed)

    def acc(sample_gids, s, c):
        num = den = 0
        for gid in sample_gids:
            for r in by_game[gid]:
                if r["system"] == s and (c == "OVERALL" or r["cat"] == c):
                    den += 1; num += r["hit"]
        return num / den if den else None

    table = {}
    for s in systems:
        table[s] = {}
        for c in cats:
            point = acc(gids, s, c)
            if point is None:
                table[s][c] = None; continue
            bs = [v for v in (acc([rng.choice(gids) for _ in gids], s, c) for _ in range(boot))
                  if v is not None]
            lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else (point, point)
            n = sum(1 for gid in gids for r in by_game[gid]
                    if r["system"] == s and (c == "OVERALL" or r["cat"] == c))
            table[s][c] = {"acc": round(point, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": n}
    return cats, table


def length_stats(rows, systems):
    """Fraction of answers over the scorer's 300-normalized-token auto-fail cap, per system (audit C3)."""
    out = {}
    for s in systems:
        sel = [r for r in rows if r["system"] == s]
        if sel:
            out[s] = {"n": len(sel), "cap_hits": sum(r["cap_hit"] for r in sel),
                      "cap_hit_frac": round(sum(r["cap_hit"] for r in sel) / len(sel), 3),
                      "mean_tokens_norm": round(sum(r["n_tokens_norm"] for r in sel) / len(sel), 1),
                      "max_tokens_norm": max(r["n_tokens_norm"] for r in sel)}
    return out


STRUCT_NOTE = ("structured = REFERENCE CEILING, NOT a competitor result: it is an exact index that fetches "
               "the target clause at the resolved version, so its 100% is TRUE BY CONSTRUCTION on lookup-"
               "style questions (definitional). We do NOT claim structure attains 100% real answer accuracy.")
SYSTEMS = ["fair-flat@5", "tgrag-graph", "structured"]


def select_games(na, nb, ids=None):
    if ids:
        byid = {g["id"]: g for g in build_games(family="a") + build_games(family="b")}
        want = [s.strip() for s in ids.split(",") if s.strip()]
        missing = [w for w in want if w not in byid]
        if missing:
            raise SystemExit(f"unknown game ids: {missing} (known: {sorted(byid)})")
        return [byid[w] for w in want]
    return build_games(family="a")[:na] + build_games(family="b")[:nb]


def run(na, nb, games_ids=None, backend="deepseek", fresh=False,
        response_type=RESPONSE_TYPE, boot=1000, out=OUT, no_resume=False,
        router="text", fresh_seed=None):
    out = Path(out)
    # ONE encoder name for BOTH arms: the fair-flat arm follows TG-RAG's TGRAG_EMBEDDER setting so a
    # leftover env var can never silently desync the two arms (MiniLM is the canonical default).
    if tr._EMB_NAME != "all-MiniLM-L6-v2":
        print(f"WARNING: TGRAG_EMBEDDER={tr._EMB_NAME!r} (non-canonical): BOTH arms will use it. "
              "Cached graphs built with a different encoder are stale — pass --fresh.", flush=True)
    enc, (qp, pp) = make_encoder(tr._EMB_NAME)
    if fresh_seed is not None:
        games = (build_games(n=na, seed=fresh_seed, family="a")
                 + build_games(n=nb, seed=fresh_seed, family="b"))
        for g in games:                       # distinct ids: content is fresh, but theme names
            g["id"] = f"{g['id']}-s{fresh_seed}"   # repeat — avoid graph-cache/row collisions
            g["title"] = f"{g.get('title', g['id'])} (s{fresh_seed})"
        print(f"FRESH-SEED confirmation: seed={fresh_seed}, {len(games)} unseen games "
              f"(protocol frozen: fixed scorer, {router} router, deepseek reader, k={K})", flush=True)
    else:
        games = select_games(na, nb, games_ids)
    rows, dropped, drop_examples, done = [], collections.Counter(), {}, set()
    # resume: reuse completed games from a compatible partial checkpoint (--no-resume/--fresh disable)
    if out.exists() and not fresh and not no_resume:
        try:
            prev = json.loads(out.read_text())
        except Exception:
            prev = None
        compat = bool(prev) and prev.get("partial") is True and all(
            prev.get(k) == v for k, v in [
                ("games", [g["id"] for g in games]), ("backend", backend), ("reader", READER),
                ("encoder", tr._EMB_NAME), ("tgrag_response_type", response_type),
                ("scorer", "v4_score2.ok2")])
        if compat:
            done = set(prev.get("completed_games") or {r["gid"] for r in prev["rows"]})
            rows = [r for r in prev["rows"] if r["gid"] in done]
            dropped = collections.Counter(prev.get("dropped_rows") or {})
            drop_examples = dict(prev.get("dropped_row_examples") or {})
            print(f"resuming {out.name}: {len(done)}/{len(games)} games already done ({sorted(done)})",
                  flush=True)
        elif prev is not None and prev.get("partial") is True:
            print(f"NOT resuming {out.name}: partial checkpoint has a different config — starting over",
                  flush=True)

    def payload(partial):
        meta = {"na": na, "nb": nb, "games": [g["id"] for g in games], "backend": backend,
                "reader": READER, "encoder": tr._EMB_NAME, "scorer": "v4_score2.ok2",
                "max_answer_tokens": MAX_ANSWER_TOKENS,
                "tgrag_response_type": response_type,
                "tgrag_answer_unwrapped": True,   # local mode's (response, retrieval_details) tuple is
                                                  # unwrapped before scoring (was stringified whole pre-C3)
                "systems": SYSTEMS, "structured_is_definitional": True, "structured_note": STRUCT_NOTE,
                "comparison": "the real comparison is tgrag-graph vs fair-flat@5",
                "completed_games": [g["id"] for g in games if g["id"] in done],
                "dropped_rows": dict(dropped),          # API-error rows excluded from accuracy, by system
                "dropped_row_examples": drop_examples,  # first error message seen per system
                "partial": partial, "length_stats": length_stats(rows, SYSTEMS)}
        if not partial:
            cats, table = summarize(rows, SYSTEMS, boot=boot)
            meta.update({"cats": cats, "table": table})
        meta["rows"] = rows
        return meta

    for gi, game in enumerate(games):
        if game["id"] in done:
            print(f"[{gi+1}/{len(games)}] {game['id']}: already done (resumed) — skip", flush=True)
            continue
        corpus = _corpus(game)
        view = game_view(game, corpus, enc, pp)
        live = view["live"]; emb = view["emb"]; M = np.stack([emb[l] for l in live]) if live else None
        # build (or REUSE — their ainsert dedupes by doc hash) the TG-RAG graph for THIS game
        wd = REPO / "external_benchmarks" / "_tgrag_vera" / game["id"]
        docs = render_editions(game, corpus)
        ed_years = parse_edition_years(docs)
        cached = wd.exists() and not fresh
        print(f"[{gi+1}/{len(games)}] {game['id']}: {'reuse cached' if cached else 'build'} TG-RAG graph "
              f"({len(docs)} editions)...", flush=True)
        try:
            g = tr.build(wd, docs, backend=backend, fresh=fresh)
        except Exception as e:
            print(f"  build FAILED: {type(e).__name__} {str(e)[:100]}"); continue
        qs = [(qi, q) for qi, q in enumerate(game["questions"]) if q["category"] in CATS]
        print(f"    querying {len(qs)} questions...", flush=True)
        for qi, q in qs:
            try:
                _gv, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            accept = accept_for(game, corpus, q, gold)
            if router == "text":
                v = route_year_text(q["query"], ed_years)
            else:                                   # oracle: generator metadata (upper bound)
                v = route_year_generic(q["query"], game, view["max_v"])
            tgt = q.get("target")
            # (1) TG-RAG full pipeline (temporal graph, local mode), THEIR response_type knob for
            #     length parity; local mode returns (response, retrieval_details) -> unwrap (C3)
            try:
                res = tr.query(g, q["query"], mode="local", response_type=response_type)
                ans = str(res[0] if isinstance(res, tuple) else res)
                rows.append(make_row("tgrag-graph", game, q, qi, v, ans, bool(ok2(ans, accept))))
            except Exception as e:
                dropped["tgrag-graph"] += 1
                drop_examples.setdefault("tgrag-graph", f"{type(e).__name__}: {str(e)[:120]}")
                print(f"  tgrag query err (row dropped): {type(e).__name__} {str(e)[:70]}")
            # (2) our fair baseline: flat@5 within-game (version-resolved) -> deepseek reader
            if M is not None:
                qvec = enc([q["query"]], qp=qp)[0]
                ranked = [live[i] for i in np.argsort(-(M @ qvec))]
                ps = sfr.passages(view, ranked[:K], v)
                fans = ask(READER, sfr.READER_SYS, sfr.build_prompt(ps, q["query"]), max_tokens=80)
                if not is_error(fans):
                    rows.append(make_row("fair-flat@5", game, q, qi, v, fans, bool(ok2(fans, accept))))
                else:
                    dropped["fair-flat@5"] += 1
                    drop_examples.setdefault("fair-flat@5", str(fans)[:120])
                    print(f"  reader err (row dropped): {str(fans)[:70]}")
            # (3) structured exact
            sans = (text_at(game, corpus, tgt, v) or "") if tgt else ""
            rows.append(make_row("structured", game, q, qi, v, sans, bool(ok2(sans, accept)) if tgt else False))
        done.add(game["id"])
        out.write_text(json.dumps(payload(partial=True), indent=2))     # checkpoint after each game

    final = payload(partial=False)
    cats, table, lstats = final["cats"], final["table"], final["length_stats"]
    out.write_text(json.dumps(final, indent=2))
    print("\n=== Direction B: TG-RAG native on VERA-Bench (answer accuracy, ok2 scorer) ===")
    print(f"(TG-RAG response_type={response_type!r}; cluster-bootstrap 95% CIs over {len({r['gid'] for r in rows})} games)")
    print(f"{'category':<20}" + "".join(f"{s:>26}" for s in SYSTEMS) + "   [structured = definitional ceiling]")
    for c in cats:
        cells = []
        for s in SYSTEMS:
            t = table[s].get(c)
            cells.append("—" if t is None else
                         f"{int(round(100*t['acc']))}% [{int(round(100*t['lo']))},{int(round(100*t['hi']))}] (n={t['n']})")
        print(f"{c:<20}" + "".join(f"{cell:>26}" for cell in cells))
    print("\nanswer-length audit (scorer auto-fails > "
          f"{MAX_ANSWER_TOKENS} normalized tokens):")
    for s, st in lstats.items():
        print(f"  {s:<14} cap-hit {st['cap_hits']}/{st['n']} ({100*st['cap_hit_frac']:.1f}%), "
              f"mean {st['mean_tokens_norm']} toks, max {st['max_tokens_norm']}")
    if dropped:
        print("dropped rows (API errors, excluded from accuracy; see dropped_row_examples in the artifact): "
              + ", ".join(f"{s}={n}" for s, n in sorted(dropped.items())))
    print(f"\nNOTE: {STRUCT_NOTE}")
    # Conclusion is CONDITIONED on the measured OVERALL CIs — never printed unconditionally.
    print("Reading: the real comparison is tgrag-graph vs fair-flat@5.")
    tg, fb = table["tgrag-graph"].get("OVERALL"), table["fair-flat@5"].get("OVERALL")
    if tg and fb:
        span = lambda t: f"{t['acc']} [{t['lo']},{t['hi']}]"
        if tg["lo"] <= fb["hi"] and fb["lo"] <= tg["hi"]:
            print(f"OVERALL CIs overlap (tgrag-graph {span(tg)} vs fair-flat@5 {span(fb)}): a tie on this run —")
            print("the published temporal graph shows no capability our fair baseline lacks here.")
        elif tg["acc"] > fb["acc"]:
            print(f"tgrag-graph OVERALL {span(tg)} EXCEEDS fair-flat@5 {span(fb)} (non-overlapping CIs):")
            print("the tie prediction does NOT hold on this run — audit for baseline weaknesses (budget, "
                  "routing, reader) before drawing any capability conclusion.")
        else:
            print(f"fair-flat@5 OVERALL {span(fb)} EXCEEDS tgrag-graph {span(tg)} (non-overlapping CIs) "
                  "on this run.")
    else:
        print("OVERALL is unavailable for one of the systems — no conclusion drawn.")
    print(f"\nwrote {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=4, help="family-a games (max 24)")
    ap.add_argument("--nb", type=int, default=2, help="family-b games (max 12)")
    ap.add_argument("--games", default=None, help="comma-separated game ids (overrides --na/--nb)")
    ap.add_argument("--backend", default="deepseek", choices=["deepseek", "qwen"])
    ap.add_argument("--fresh", action="store_true", help="rebuild TG-RAG graphs even if cached")
    ap.add_argument("--response-type", default=RESPONSE_TYPE,
                    help='TG-RAG QueryParam.response_type; pass "Multiple Paragraphs" to reproduce the pre-C3 verbose setting')
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the 95%% CIs")
    ap.add_argument("--cats", default=None,
                    help="comma-separated category override (default: the 6 fair-suite CATS); "
                         "e.g. relative_date,reenact_current,reenact_history for the audit R3 run")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-resume", action="store_true",
                    help="re-evaluate every game even if --out holds a compatible partial checkpoint")
    ap.add_argument("--router", default="text", choices=["text", "oracle"],
                    help="version router for the fair/structured arms: text = question + rendered "
                         "edition headers only (PRIMARY); oracle = generator metadata (upper bound)")
    ap.add_argument("--fresh-seed", type=int, default=None,
                    help="mint UNSEEN games at this generator seed (frozen-protocol confirmation run)")
    a = ap.parse_args()
    if a.cats:
        global CATS
        CATS = [c.strip() for c in a.cats.split(",")]
        print(f"category override: {CATS}", flush=True)
    run(a.na, a.nb, games_ids=a.games, backend=a.backend, fresh=a.fresh,
        response_type=a.response_type, boot=a.boot, out=a.out, no_resume=a.no_resume,
        router=a.router, fresh_seed=a.fresh_seed)


if __name__ == "__main__":
    raise SystemExit(main())
