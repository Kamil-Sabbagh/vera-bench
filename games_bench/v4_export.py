#!/usr/bin/env python3
"""Export the v4 benchmark to a released, citable artifact + metadata.

Produces:
  data/v4_benchmark.jsonl          one row per question: STABLE ID + canary + query +
                                   deterministically-DERIVED gold + difficulty tags.
  data/v4_benchmark.croissant.json Croissant (MLCommons) machine-readable metadata
                                   describing that JSONL, so it can be hosted on
                                   Hugging Face / Dataverse and pass the NeurIPS D&B
                                   metadata check.

Two reviewer-facing properties baked in here:
  * STABLE, contamination-resistant IDs  (id = sat-v4-<game>-<NNN>, + content hash)
  * A CANARY string in every row + the manifest, so future training-set membership of
    this benchmark is detectable (BIG-bench-style canary).

Gold is recomputed from the op-log via derive_gold — never hand-typed. Deterministic;
re-running reproduces byte-identical output. Run: python -m games_bench.v4_export
"""
from __future__ import annotations
import json, hashlib
from pathlib import Path

from games_bench.v4_games import GAMES, _corpus, derive_gold
from games_bench.v4_score2 import accept_for

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
REPO_URL = "https://github.com/Kamil-Sabbagh/Structure-Aware-Temporal-Graph-RAG-SAT-Graph-RAG-"
VERSION = "4.0.0"
# Fixed canary GUID (BIG-bench style). If this string appears in a model's training data,
# the model has seen this benchmark. Do NOT remove it from released copies.
CANARY = "SAT-GRAPH-RAG TEMPORAL-LEGAL QA v4 CANARY a1f4c2e9-7b30-4d6e-9c2a-benchmark-do-not-train"

CATEGORY_HOPS = {"as_of_multi": 0, "change_multi": 0, "cross_ref": 1,
                 "temporal_cross_ref": 1, "temporal_multi_hop": 2,
                 "reenact_current": 0, "reenact_history": 0}


def _n_amend(game, target):
    n = 0
    for am in game["amendments"]:
        for ch in am["changes"]:
            lab = ch[1][0] if ch[0] == "INSERT" else ch[1]
            if lab == target:
                n += 1
    return n


def build_rows():
    rows = []
    for game in GAMES:
        corpus = _corpus(game)
        for i, q in enumerate(game["questions"]):
            qid = f"sat-v4-{game['id']}-{i:03d}"
            chash = hashlib.sha1(f"{game['id']}|{q['category']}|{q['query']}".encode()).hexdigest()[:8]
            try:
                gv, gtext = derive_gold(game, corpus, q)
                gyear = game["years"][gv] if gv < len(game["years"]) else None
            except Exception:
                gv, gtext, gyear = None, None, None    # text categories (reenact_history) may be open
            acc = accept_for(game, corpus, q, gtext) if gtext else {"kind": "unscorable", "variants": []}
            rows.append({
                "id": qid,
                "content_hash": chash,
                "canary": CANARY,
                "game": game["id"],
                "game_title": game["title"],
                "category": q["category"],
                "query": q["query"],
                "target_clause": q.get("target"),
                "pointer_clause": q.get("pointer"),
                "as_of_year": q.get("as_of"),
                "amendment_no": q.get("amendment"),
                "gold_edition_index": gv,
                "gold_edition_year": gyear,
                "gold_text": gtext,
                "n_amendments_to_target": _n_amend(game, q.get("target")),
                "reference_hops": CATEGORY_HOPS.get(q["category"], 0),
                # scorer v2: per-item key-fact CONTAINMENT spec, derived from this item's
                # own gold (number word+digit anchored to noun, or a discriminative span
                # unique to the gold clause within the game). See v4_score2.py + audit.
                "accept_kind": acc["kind"],
                "accept_any": acc["variants"],
                "accept_keyterms": acc.get("keyterms"),
                "accept_keyterms_min": acc.get("k_min", 0),
                "accept_sentences": acc.get("sentences"),
                "deterministically_scorable": bool(acc["variants"] or acc.get("keyterms")),
            })
    return rows


_FIELDS = [
    ("id", "sc:Text", "Stable unique question identifier (sat-v4-<game>-<NNN>)."),
    ("content_hash", "sc:Text", "SHA1[:8] of game|category|query — integrity / dedup key."),
    ("canary", "sc:Text", "Benchmark canary string; presence in training data indicates contamination."),
    ("game", "sc:Text", "Invented game id the question is about."),
    ("game_title", "sc:Text", "Human-readable game title."),
    ("category", "sc:Text", "Question category (point_in_time / change / cross_ref / temporal / multi_hop ...)."),
    ("query", "sc:Text", "The natural-language question."),
    ("target_clause", "sc:Text", "Clause holding the answer (terminal of any reference chain)."),
    ("pointer_clause", "sc:Text", "Referring clause, for cross-reference questions (nullable)."),
    ("as_of_year", "sc:Integer", "Version selector: rules in force in this year (nullable)."),
    ("amendment_no", "sc:Integer", "Version selector: a named amendment number (nullable)."),
    ("gold_edition_index", "sc:Integer", "Edition index the gold was resolved at."),
    ("gold_edition_year", "sc:Integer", "Edition year the gold was resolved at."),
    ("gold_text", "sc:Text", "DETERMINISTIC gold answer text, recomputed from the op-log."),
    ("n_amendments_to_target", "sc:Integer", "Difficulty: number of amendments touching the target clause."),
    ("reference_hops", "sc:Integer", "Difficulty: reference-chain length to the terminal clause."),
    ("deterministically_scorable", "sc:Boolean", "Whether the exact-match metric applies to this row."),
]


def croissant(jsonl_name, sha256):
    fid = jsonl_name
    return {
        "@context": {
            "@language": "en", "@vocab": "https://schema.org/",
            "sc": "https://schema.org/", "cr": "http://mlcommons.org/croissant/",
            "dct": "http://purl.org/dc/terms/",
            "data": {"@id": "cr:data", "@type": "@json"},
            "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
            "extract": "cr:extract", "field": "cr:field", "fileObject": "cr:fileObject",
            "format": "cr:format", "includes": "cr:includes", "column": "cr:column",
            "recordSet": "cr:recordSet", "source": "cr:source", "key": "cr:key",
        },
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": "SAT-TemporalLegalQA-v4",
        "description": ("A contamination-free benchmark for question answering over VERSIONED rules: "
                        "32 invented board-game rulebooks that evolve through dated editions and "
                        "numbered amendments, a clean analogue of temporal-legal corpora. Gold answers "
                        "are recomputed deterministically from an event-sourced change-log (never "
                        "hand-typed, never LLM-judged). Includes point-in-time, amendment-change, "
                        "cross-reference, multi-hop, repeal/re-enact, analytic/aggregate, and "
                        "implicit-reference categories."),
        "version": VERSION,
        "url": REPO_URL,
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "citeAs": "SAT-Graph-RAG Temporal-Legal Versioned-Rule QA Benchmark (v4), 2026.",
        "keywords": ["temporal QA", "legal NLP", "versioned documents", "retrieval-augmented generation",
                     "synthetic benchmark", "deterministic gold", "contamination-free"],
        "distribution": [{
            "@type": "cr:FileObject", "@id": fid, "name": fid,
            "description": "One JSON object per question, with stable id and deterministic gold.",
            "contentUrl": fid, "encodingFormat": "application/jsonlines", "sha256": sha256,
        }],
        "recordSet": [{
            "@type": "cr:RecordSet", "@id": "questions", "name": "questions",
            "description": "Versioned-rule QA items with deterministic gold and difficulty tags.",
            "key": {"@id": "questions/id"},
            "field": [{
                "@type": "cr:Field", "@id": f"questions/{name}", "name": name,
                "description": desc, "dataType": dtype,
                "source": {"fileObject": {"@id": fid}, "extract": {"column": name}},
            } for name, dtype, desc in _FIELDS],
        }],
    }


def build_rows_v4h():
    """Heterogeneous-set rows (families A and B), same schema as the 32-game export."""
    from games_bench.v4h_gen import build_games, _corpus as _hc
    from games_bench.v4_score2 import accept_for as _af
    rows = []
    for fam in ("a", "b"):
        for game in build_games(family=fam):
            corpus = _hc(game)
            for i, q in enumerate(game["questions"]):
                gv, gtext = derive_gold(game, corpus, q)
                acc = _af(game, corpus, q, gtext)
                rows.append({
                    "id": f"sat-v4h-{game['id']}-{i:03d}",
                    "content_hash": hashlib.sha1(
                        f"{game['id']}|{q['category']}|{q['query']}".encode()).hexdigest()[:8],
                    "canary": CANARY, "schema_family": fam.upper(),
                    "game": game["id"], "game_title": game["title"],
                    "category": q["category"], "query": q["query"],
                    "paraphrases": q.get("paraphrases", []),
                    "target_clause": q.get("target"), "pointer_clause": q.get("pointer"),
                    "as_of_year": q.get("as_of"), "amendment_no": q.get("amendment"),
                    "gold_edition_index": gv,
                    "gold_edition_year": game["years"][gv] if gv < len(game["years"]) else None,
                    "gold_text": gtext,
                    "n_amendments_to_target": q.get("_n_amend", 0),
                    "reference_hops": q.get("_hops", 0),
                    "accept_kind": acc["kind"], "accept_any": acc["variants"],
                    "accept_keyterms": acc.get("keyterms"),
                    "accept_keyterms_min": acc.get("k_min", 0),
                    "accept_sentences": acc.get("sentences"),
                    "deterministically_scorable": bool(acc["variants"] or acc.get("keyterms")),
                })
    return rows


def main():
    rows = build_rows()
    jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    jpath = DATA / "v4_benchmark.jsonl"
    jpath.write_text(jsonl)
    sha = hashlib.sha256(jsonl.encode()).hexdigest()
    cpath = DATA / "v4_benchmark.croissant.json"
    cpath.write_text(json.dumps(croissant("v4_benchmark.jsonl", sha), indent=2, ensure_ascii=False))

    # heterogeneous set (families A+B) — same packaged form
    hrows = build_rows_v4h()
    hjson = "\n".join(json.dumps(r, ensure_ascii=False) for r in hrows) + "\n"
    (DATA / "v4h_benchmark.jsonl").write_text(hjson)
    hsha = hashlib.sha256(hjson.encode()).hexdigest()
    hcro = croissant("v4h_benchmark.jsonl", hsha)
    hcro["name"] = "SAT-TemporalLegalQA-v4h"
    hcro["description"] = ("Heterogeneous generated companion set: seed-reproducible games in two "
                           "structurally distinct schema families (contest/score motif; standards/"
                           "fees motif), build-time verified, with per-item deterministic accept "
                           "specs and date-phrase paraphrases.")
    (DATA / "v4h_benchmark.croissant.json").write_text(json.dumps(hcro, indent=2, ensure_ascii=False))
    print(f"exported v4h: {len(hrows)} questions "
          f"({sum(r['schema_family']=='A' for r in hrows)} family-A, "
          f"{sum(r['schema_family']=='B' for r in hrows)} family-B); sha256 {hsha[:16]}…")

    scorable = sum(r["deterministically_scorable"] for r in rows)
    by_cat = {}
    for r in rows:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    print(f"exported {len(rows)} questions across {len({r['game'] for r in rows})} games "
          f"({scorable} deterministically-scorable)")
    print("by category:", {k: by_cat[k] for k in sorted(by_cat)})
    print(f"jsonl sha256: {sha}")
    print(f"canary: {CANARY}")
    print(f"wrote {jpath}")
    print(f"wrote {cpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
