#!/usr/bin/env python3
"""Router text-derivability audit for Direction B (audit fix R2 — the reviewers' top finding).

THE ATTACK: Direction B's fair-flat arm (scripts/tgrag_verabench.py) resolves each question's
version with route_year_generic (games_bench/v4h_eval.py), which consumes GOLD generator
metadata — game['amendments'] (amendment number -> version) and game['years'] — while TG-RAG
gets only the rendered edition text. If the router is an oracle, the fair baseline isn't fair.

THE ANSWER THIS SCRIPT COMPUTES (mirroring the paper's 384/384 header-parse check on ECT-QA):
for the SAME 300 questions the full-36 Direction B run used, does a router built ONLY from
information present in (a) the question text and (b) the rendered corpus text reach the same
version as the gold router?

  gold route : route_year_generic(query, game, max_v)                 [generator metadata]
  text route : first literal year parsed from the QUESTION TEXT, mapped through the
               year->version table parsed from the RENDERED EDITION HEADERS ("Official Rules
               of X, in force from the year Y." — the text every system, incl. TG-RAG, saw);
               no year in the question -> latest rendered edition.
               NO access to game['amendments'] or game['years'].

Fidelity guarantees:
  * question selection + edition rendering REUSE THE ACTUAL CODE OBJECTS of
    scripts/tgrag_verabench.py (game_labels/text_at/render_editions/select_games extracted by
    AST — importing the module would load the external TG-RAG package);
  * CATS come from scripts/sat_fair_rag_eval.py exactly as tgrag_verabench.py takes them;
  * every (gid, qid, query, gold version) is cross-checked 1:1 against the rows of the actual
    Direction B artifact games_bench/data/tgrag_verabench_full36.json.

Every disagreement is recorded and classified:
  * requires_gold_metadata — the routing information is genuinely absent from the rendered
    corpus (e.g. amendment-number->edition mapping, which render_editions never prints);
  * parser_gap — the information WAS in the text and a better parser would recover it.
For each disagreement we also record answer_preserved: whether the target clause's text at the
TEXT-routed version still passes the audited scorer (i.e. whether the routing miss would even
change the structured-retrieval outcome).

Run:    .venv/bin/python scripts/verab_router_derivability.py
Writes: games_bench/data/verab_router_derivability.json
"""
from __future__ import annotations
import ast, collections, importlib.util, json, re, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from games_bench.v4h_gen import build_games, _corpus                  # noqa: E402
from games_bench.v4h_eval import route_year_generic                   # noqa: E402
from games_bench.v4_games import derive_gold                          # noqa: E402
from games_bench.v4_score2 import accept_for, ok2                     # noqa: E402

OUT = REPO / "games_bench" / "data" / "verab_router_derivability.json"
DIRB = REPO / "games_bench" / "data" / "tgrag_verabench_full36.json"

# CATS exactly as Direction B takes them (tgrag_verabench.py: CATS = sfr.CATS)
_sfr = importlib.util.spec_from_file_location("sfr", str(REPO / "scripts" / "sat_fair_rag_eval.py"))
sfr = importlib.util.module_from_spec(_sfr); _sfr.loader.exec_module(sfr)
CATS = sfr.CATS


def load_directionb_funcs():
    """Extract tgrag_verabench.py's question-selection + edition-rendering functions by AST and
    exec them, so this audit runs the SAME code Direction B ran (the module itself can't be
    imported here: its top level loads the external Temporal-GraphRAG package)."""
    names = {"game_labels", "text_at", "render_editions", "select_games"}
    path = REPO / "scripts" / "tgrag_verabench.py"
    tree = ast.parse(path.read_text())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = names - {f.name for f in fns}
    if missing:
        raise SystemExit(f"tgrag_verabench.py no longer defines {sorted(missing)} — update this audit")
    ns = {"build_games": build_games}
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(path), "exec"), ns)
    return ns


# ── the TEXT side ─────────────────────────────────────────────────────────────
HDR_BODY = re.compile(r"in force from the year (\d{4})\.")            # edition header line
HDR_TITLE = re.compile(r"rules in force from (\d{4})$")               # edition doc title
YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")                           # same year grammar as gold
AMEND = re.compile(r"Amendment No\.\s*(\d+)")


def parse_edition_years(docs):
    """The year->version table a text-only reader builds from the rendered corpus: one stamped
    year per edition doc, versions = chronological rank. Returns (sorted years, headers parsed,
    headers total) — the parsed count is the mirror of the paper's ECT-QA header-parse check."""
    yrs, parsed = [], 0
    for d in docs:
        mb = HDR_BODY.search(d["doc"])
        mt = HDR_TITLE.search(d["title"])
        if mb and mt and mb.group(1) == mt.group(1):
            parsed += 1
        y = mb.group(1) if mb else (mt.group(1) if mt else None)
        if y is not None:
            yrs.append(int(y))
    return sorted(yrs), parsed, len(docs)


def route_text_only(query: str, ed_years: list[int]) -> int:
    """Text-derivable router: first literal year in the QUESTION, resolved against the years
    printed in the RENDERED edition headers; no year -> latest rendered edition. Uses nothing
    from game['amendments'] or game['years']."""
    m = YEAR.search(query)
    if m:
        y = int(m.group(1))
        inforce = [i for i, ey in enumerate(ed_years) if ey <= y]
        return inforce[-1] if inforce else 0
    return len(ed_years) - 1


def main():
    dirb = json.loads(DIRB.read_text())
    ref = {(r["gid"], r["qid"]): r for r in dirb["rows"] if r["system"] == "structured"}
    fns = load_directionb_funcs()
    games = fns["select_games"](dirb.get("na", 24), dirb.get("nb", 12))
    assert [g["id"] for g in games] == dirb["games"], "game selection drifted from the Direction B run"

    n = agree = 0
    by_cat = collections.defaultdict(lambda: [0, 0])
    disagreements = []
    hdr_parsed = hdr_total = 0
    table_matches = 0                       # games where the text table == generator years
    games_with_amendment_token = 0          # rendered docs mentioning 'Amendment' (expect 0)
    crosscheck_mismatches = []
    ordinal = [0, 0]                        # eventive fallback heuristic: amendment k -> edition k

    for game in games:
        corpus = _corpus(game)
        max_v = corpus.max_v
        docs = fns["render_editions"](game, corpus)
        ed_years, p, t = parse_edition_years(docs)
        hdr_parsed += p; hdr_total += t
        table_matches += int(ed_years == list(game["years"][:max_v + 1]))
        games_with_amendment_token += int(any("Amendment" in d["doc"] for d in docs))

        for qi, q in enumerate(game["questions"]):
            if q["category"] not in CATS:
                continue
            gold_v = route_year_generic(q["query"], game, max_v)
            text_v = route_text_only(q["query"], ed_years)
            r = ref.get((game["id"], qi))
            if r is None or r["query"] != q["query"] or r["version"] != gold_v:
                crosscheck_mismatches.append({"gid": game["id"], "qid": qi,
                                              "have": [q["query"], gold_v],
                                              "artifact": None if r is None else [r["query"], r["version"]]})
            n += 1
            by_cat[q["category"]][0] += 1
            if text_v == gold_v:
                agree += 1
                by_cat[q["category"]][1] += 1
                continue

            # ── characterize the disagreement ────────────────────────────────
            has_year = bool(YEAR.search(q["query"]))
            am = AMEND.search(q["query"])
            # would the miss even change the structured-retrieval outcome?
            _gv, gold = derive_gold(game, corpus, q)
            acc = accept_for(game, corpus, q, gold)
            tgt = q.get("target")
            t_text = fns["text_at"](game, corpus, tgt, text_v) if tgt else None
            answer_preserved = bool(ok2(t_text or "", acc))
            if am and not has_year:
                # eventive: the question names an amendment EVENT, no literal year; the rendered
                # editions print edition years but never amendment numbers/dates, so the
                # number->edition mapping exists only in game['amendments'].
                k = int(am.group(1))
                vh = min(k, max_v)
                ordinal[0] += 1; ordinal[1] += int(vh == gold_v)
                cls = "requires_gold_metadata"
                why = (f"question names 'Amendment No. {k}' with no literal year; render_editions "
                       f"prints edition years only (no amendment records), so amendment-number->"
                       f"edition is not recoverable from the Direction-B rendered corpus")
            else:
                cls = "parser_gap"
                why = ("routing information present in question/corpus text but missed by the "
                       f"text parser (year_in_question={has_year}, amendment_cue={bool(am)})")
            disagreements.append({
                "gid": game["id"], "qid": qi, "cat": q["category"],
                "variant": q.get("_variant"), "query": q["query"],
                "gold_v": gold_v, "text_v": text_v,
                "gold_v_year": game["years"][gold_v], "text_v_year": ed_years[text_v],
                "classification": cls, "why": why, "answer_preserved": answer_preserved,
            })

    # ── impact on the actual Direction B result (from the run's own rows) ─────
    # On the disagreement set, what did each system score, and what is fair-flat's WORST-CASE
    # overall if every mis-routable, non-answer-preserved item is counted as a miss? This bounds
    # how much the gold route could have bought the baseline.
    dis_keys = {(d["gid"], d["qid"]) for d in disagreements}
    pres_keys = {(d["gid"], d["qid"]) for d in disagreements if d["answer_preserved"]}
    impact = {}
    for s in dirb["systems"]:
        rows_s = [r for r in dirb["rows"] if r["system"] == s]
        on_dis = [r for r in rows_s if (r["gid"], r["qid"]) in dis_keys]
        impact[s] = {"overall": dirb["table"][s]["OVERALL"],
                     "on_disagreement_items": [sum(r["hit"] for r in on_dis), len(on_dis)]}
    ff = [r for r in dirb["rows"] if r["system"] == "fair-flat@5"]
    worst = sum(0 if ((r["gid"], r["qid"]) in dis_keys and (r["gid"], r["qid"]) not in pres_keys)
                else r["hit"] for r in ff)
    impact["fair_flat_worst_case_overall"] = {
        "hits": worst, "n": len(ff), "acc": round(worst / len(ff), 3),
        "note": ("fair-flat@5 overall if every disagreement item whose text-routed version fails "
                 "the scorer is counted as a miss — the maximum the gold route could have bought "
                 "the baseline; compare against tgrag-graph's overall CI")}

    # ── report ────────────────────────────────────────────────────────────────
    print(f"Direction-B router text-derivability: {agree}/{n} questions "
          f"({100*agree/n:.1f}%) — text-only route == gold (metadata) route")
    print(f"\nper category:")
    for c in CATS:
        tt, aa = by_cat[c][0], by_cat[c][1]
        if tt:
            print(f"  {c:<22}{aa}/{tt}" + ("" if aa == tt else "   <- disagreements here"))
    print(f"\nedition-header parse check (mirror of the ECT-QA 384/384 check): "
          f"{hdr_parsed}/{hdr_total} rendered editions parsed; year->version table equals the "
          f"generator's years in {table_matches}/{len(games)} games")
    print(f"rendered corpus mentions 'Amendment' in {games_with_amendment_token}/{len(games)} games "
          f"(0 = the amendment table is genuinely absent from what TG-RAG read)")
    print(f"artifact cross-check vs {DIRB.name}: "
          f"{n - len(crosscheck_mismatches)}/{n} rows match (query + gold version); "
          f"{len(crosscheck_mismatches)} mismatches")
    if disagreements:
        by_cls = collections.Counter(d["classification"] for d in disagreements)
        pres = sum(d["answer_preserved"] for d in disagreements)
        print(f"\n{len(disagreements)} disagreements: {dict(by_cls)}")
        print(f"  answer_preserved despite mis-route: {pres}/{len(disagreements)} "
              f"(target text at the text-routed version still passes the scorer)")
        print(f"  eventive ordinal fallback ('amendment k = edition k', text-derivable assumption, "
              f"not guaranteed): {ordinal[1]}/{ordinal[0]} correct")
        for d in disagreements[:5]:
            print(f"    e.g. {d['gid']} [{d['cat']}] gold v{d['gold_v']} vs text v{d['text_v']}: "
                  f"{d['query'][:90]}")
        print("\nimpact on the actual Direction B run (from its own rows):")
        for s in dirb["systems"]:
            h, tt = impact[s]["on_disagreement_items"]
            ov = impact[s]["overall"]
            print(f"  {s:<14} on disagreement items: {h}/{tt}; overall {ov['acc']} "
                  f"[{ov['lo']},{ov['hi']}]")
        wc = impact["fair_flat_worst_case_overall"]
        print(f"  fair-flat@5 WORST-CASE overall (all non-preserved disagreement items -> miss): "
              f"{wc['hits']}/{wc['n']} = {wc['acc']}")

    out = {
        "provenance": {
            "script": "scripts/verab_router_derivability.py",
            "direction_b_artifact": DIRB.name,
            "gold_router": "games_bench/v4h_eval.py::route_year_generic (generator metadata)",
            "text_router": ("first literal year in the question resolved against the years printed "
                            "in the rendered edition headers; no year -> latest rendered edition; "
                            "no access to game['amendments'] or game['years']"),
            "question_selection": ("select_games + CATS filter, code objects extracted from "
                                   "scripts/tgrag_verabench.py; CATS from scripts/sat_fair_rag_eval.py"),
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "n": n, "agree": agree,
        "by_category": {c: {"n": by_cat[c][0], "agree": by_cat[c][1]} for c in CATS if by_cat[c][0]},
        "edition_header_check": {
            "editions_total": hdr_total, "editions_parsed": hdr_parsed,
            "year_version_table_matches_generator_games": [table_matches, len(games)],
        },
        "amendment_metadata_in_rendered_text": {
            "games_with_token": games_with_amendment_token, "games": len(games),
            "note": ("render_editions stamps edition years only; amendment numbers/dates appear "
                     "nowhere in the rendered corpus (they DO appear in the fuller "
                     "v4_leaderboard._game_corpus_text dump, which Direction B does not use)"),
        },
        "artifact_crosscheck": {"rows_checked": n, "mismatches": crosscheck_mismatches},
        "eventive_ordinal_heuristic": {
            "n": ordinal[0], "hits": ordinal[1],
            "note": ("text-derivable ASSUMPTION (amendment No. k took effect at edition k), not a "
                     "guaranteed derivation — reported for context, not used by the text router"),
        },
        "direction_b_impact": impact,
        "disagreements": disagreements,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
