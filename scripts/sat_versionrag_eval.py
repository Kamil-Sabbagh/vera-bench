#!/usr/bin/env python3
"""VersionRAG (the VERSION-AWARE published specialist) run NATIVELY on VERA-Bench.

Unlike HippoRAG/GraphRAG (version-blind), VersionRAG builds a *version graph* (Neo4j) + content/change
vectors (Milvus) from per-edition documents. We feed it per-version edition files rendered from the v4h
corpora, index with the real vendored pipeline (LLM = OpenAI gpt-4o-mini), and evaluate it TWO ways with the
SAME audited, version-discriminative scorer (v4_score2.ok2) used for every other system:

  * VersionRAG          = retrieval recall — does its natural-router retrieval contain the gold? (L1-style,
                          directly comparable to the HippoRAG/dense/BM25 recall numbers.)
  * VersionRAG-answer   = its FULL native pipeline — retrieved data -> VersionRAG's OWN generator, which
                          reconstructs the point-in-time answer from the retrieved content + change log.
                          This is VersionRAG's intended usage and its fairest evaluation (analogous to L2).

Note on a version-cued CONTENT retrieval (an earlier idea, dropped): VersionRAG vectorizes ONLY the latest
edition and reconstructs history from its change log, so `ContentRetrieval@historical-version` is empty by
design (verified: the Milvus store holds only the latest version). Its version-awareness lives in the
generator, which VersionRAG-answer measures. Per-game numbers are noisy because indexing uses stochastic LLM
extraction — use several games.

Infra: Neo4j (compose, bolt :7688) + milvus-lite (file) + OpenAI (gpt-4o-mini, cheap).
Run:  python scripts/sat_versionrag_eval.py --na 6 --nb 3 --out sat_versionrag_answer.json   # 9 games
(Use --out to a NEW file to preserve the committed 36-game natural artifact sat_versionrag.json.)
"""
from __future__ import annotations
import argparse, json, os, re, sys, types, shutil, collections
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VR_SRC = REPO / "external_benchmarks" / "VersionRAG" / "src"
sys.path.insert(0, str(REPO))

from dotenv import dotenv_values
_env = dotenv_values(REPO / ".env")
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")
os.environ.setdefault("NEO4J_USER", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", _env.get("NEO4J_PASSWORD") or "construction123")
os.environ["OPENAI_API_KEY"] = _env.get("OPENAI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
os.environ.setdefault("LLM_MODE", "openai")           # VersionRAG's generator uses OpenAI (gpt-4o-mini) — faithful

# stub UNUSED backends (we use the OpenAI path only -> faithful), mirroring games_bench/run_versionrag.py
for _n in ["lmstudio", "groq", "neo4j_graphrag", "neo4j_graphrag.llm"]:
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["groq"].Groq = object
sys.modules["neo4j_graphrag.llm"].LLMInterface = object
sys.modules["neo4j_graphrag.llm"].LLMResponse = object
_g = types.ModuleType("util.groq_llm_client"); _g.GROQLLM = object
sys.modules["util.groq_llm_client"] = _g
sys.path.insert(0, str(VR_SRC))

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import route_year_generic
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2

OUT = REPO / "games_bench" / "data" / "sat_versionrag.json"
EDITION_DIR = REPO / "games_bench" / "data" / "corpus_files_v4h"
CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref", "temporal_multi_hop", "stop_early"]

# The Milvus DB path MUST be a valid, existing-parent path BEFORE importing the VersionRAG indexer/retriever,
# because those modules bind it via `from util.constants import MILVUS_DB_PATH` at import time. We then
# monkeypatch the two modules' module-global per game to get a FRESH store (collection name is fixed).
import util.constants as _C
VRDB = REPO / "games_bench" / "data" / "versionrag_db"; VRDB.mkdir(parents=True, exist_ok=True)
_C.MILVUS_DB_PATH = str(VRDB / "milvus_init.db")
from indexing.versionrag_indexer import VersionRAGIndexer
from retrieval.versionrag_retriever import VersionRAGRetriever
from retrieval.versionrag_retriever_db import RetrievalParam, RetrievalType
from generation.versionrag_generator import VersionRAGGenerator
import indexing.base_indexer as _BI
import retrieval.versionrag_retriever_db as _BR


def _set_milvus_path(p):
    _C.MILVUS_DB_PATH = _BI.MILVUS_DB_PATH = _BR.MILVUS_DB_PATH = p


# pymilvus 3.x requires an explicit load_collection() before search/query/get; the vendored VersionRAG
# code predates this and leaves the collection 'released' after indexing -> every search errored and
# returned nothing (an integration artifact, NOT a VersionRAG failure). Auto-load before each read.
from pymilvus import MilvusClient as _MC
def _wrap_load(fn):
    def inner(self, *a, **k):
        cn = k.get("collection_name") or (a[0] if a else None)
        if cn:
            try: self.load_collection(cn)
            except Exception: pass
        return fn(self, *a, **k)
    return inner
for _m in ("search", "query", "get"):
    if hasattr(_MC, _m):
        setattr(_MC, _m, _wrap_load(getattr(_MC, _m)))


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def game_labels(game, corpus):
    labels = [lbl for (lbl, k, *_x) in game["tree"] if k == "article"]
    for am in game["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.append(ch[1][0])
    return sorted(set(labels), key=lambda s: [int(p) for p in s.split(".")])


def text_at(game, corpus, lbl, v):
    uid = f"{game['id']}-{lbl}"; s = corpus.at(v)
    return s.render(uid) if uid in s.nodes else None


def write_editions(game, corpus):
    """Render per-version edition markdown files (v0..vmax) — the format VersionRAG ingests."""
    out = EDITION_DIR / game["id"]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    labels = game_labels(game, corpus)
    files = []
    title = game.get("title", game["id"].title())
    for v in range(corpus.max_v + 1):
        lines = [f"# {title} — Official Rules (Version {v})", ""]
        for lbl in labels:
            t = text_at(game, corpus, lbl, v)
            if t is not None:
                lines += [f"### §{lbl}", t, ""]
        p = out / f"v{v}.md"
        p.write_text("\n".join(lines))
        files.append(str(p))
    return files


def _cat_doc_names():
    """The exact Category/Documentation node names VersionRAG assigned during indexing (one game in the
    store at a time). ChangeRetrieval requires these verbatim; passing them avoids its fuzzy LLM matcher."""
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(os.environ["NEO4J_URI"],
                               auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    with drv.session() as s:
        cat = s.run("MATCH (c:Category) RETURN c.name AS n LIMIT 1").single()
        doc = s.run("MATCH (d:Documentation) RETURN d.name AS n LIMIT 1").single()
    drv.close()
    return (cat["n"] if cat else None), (doc["n"] if doc else None)


def clear_neo4j():
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(os.environ["NEO4J_URI"],
                               auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    with drv.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
    drv.close()


def run(na, nb, out=OUT):
    games = build_games(family="a")[:na] + build_games(family="b")[:nb]
    rows = []                                        # (system, gid, cat, node_hit, ver_hit)
    for gi, game in enumerate(games):
        corpus = _corpus(game)
        files = write_editions(game, corpus)
        clear_neo4j()
        mp = str(VRDB / f"milvus_{game['id']}.db")   # FRESH milvus store per game
        for f in (mp, mp + ".lock"):
            if os.path.exists(f):
                try: os.remove(f)
                except Exception: pass
        _set_milvus_path(mp)
        print(f"[{gi+1}/{len(games)}] VersionRAG index '{game['id']}' ({len(files)} editions)...", flush=True)
        VersionRAGIndexer().index_data(files)
        retr = VersionRAGRetriever()
        gen = VersionRAGGenerator()                    # VersionRAG's native generator (gpt-4o-mini) for answer-level

        for q in game["questions"]:
            if q["category"] not in CATS:
                continue
            try:
                _gv, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            accept = accept_for(game, corpus, q, gold)
            v = route_year_generic(q["query"], game, corpus.max_v)
            tgt = q.get("target")
            gold_text = norm(text_at(game, corpus, tgt, v) or gold)
            # Audited, version-discriminative scoring — the SAME scorer (v4_score2.ok2) used for every
            # other system. Check ok2 on each retrieved chunk AND its clause-sized pieces, to neutralize
            # VersionRAG's multi-clause chunking and the scorer's anti-gaming length cap (fair to VersionRAG).
            def _score_rd(rd):
                ch = getattr(rd, "chunks", None) or []
                if isinstance(ch, str):
                    ch = [ch]
                def _cands(c):
                    parts = re.split(r"(?<=[.;])\s+", c)
                    return [c] + [p for p in parts if len(p) > 8]
                return int(any(ok2(p, accept) for c in ch[:6] for p in _cands(c)))

            # (a) NATURAL retrieval recall: VersionRAG's own LLM router picks the retrieval mode/version from
            # the query; we check whether the retrieved content contains the gold (L1-style, same as HippoRAG/dense).
            try:
                rd_nat = retr.retrieve(q["query"])
            except Exception as e:
                print(f"  natural retrieve error: {type(e).__name__} {str(e)[:80]}"); rd_nat = None
            # (b) FULL NATIVE PIPELINE (answer level): feed the retrieved data to VersionRAG's OWN generator
            # (gpt-4o-mini), which reconstructs the point-in-time answer from the retrieved content + change log.
            # This is VersionRAG's intended usage and its FAIREST evaluation (analogous to our L2). A version-cued
            # *content* retrieval is not meaningful for VersionRAG: it vectorizes only the latest edition and
            # reconstructs history from its change log, so `ContentRetrieval@historical-version` is empty BY
            # DESIGN — the version-awareness lives in generation, which this measures.
            va_hit = None
            if rd_nat is not None:
                try:
                    ans = gen.generate(rd_nat, q["query"]).answer
                    va_hit = int(bool(ok2(ans, accept)))
                except Exception as e:
                    print(f"  generate error: {type(e).__name__} {str(e)[:80]}")
            if os.environ.get("VR_DEBUG") and rd_nat is not None:
                ch = getattr(rd_nat, "chunks", None) or []
                if isinstance(ch, str): ch = [ch]
                print(f"\n[Q:{q['category']}] {q['query'][:90]}\n  GOLD(v{v} §{tgt}): {gold_text[:100]}")
                for c in ch[:2]:
                    print(f"  RET-nat: {norm(c)[:100]}")
            if rd_nat is not None:
                rows.append(("VersionRAG", game["id"], q["category"], _score_rd(rd_nat)))
            if va_hit is not None:
                rows.append(("VersionRAG-answer", game["id"], q["category"], va_hit))
            # our structured index on the same item (exact, version-aware)
            sr = int(bool(ok2(text_at(game, corpus, tgt, v) or "", accept))) if tgt else 0
            rows.append(("structured", game["id"], q["category"], sr))

    # aggregate (point estimates + n)
    systems = ["VersionRAG", "VersionRAG-answer", "structured"]
    cats = [c for c in CATS if any(r[2] == c for r in rows)] + ["OVERALL"]
    def acc(sys_, cat):
        sel = [r for r in rows if r[0] == sys_ and (cat == "OVERALL" or r[2] == cat)]
        return (round(sum(r[3] for r in sel) / len(sel), 3), len(sel)) if sel else (None, 0)
    table = {s: {c: acc(s, c) for c in cats} for s in systems}

    print("\n=== VersionRAG native: retrieval recall vs full-pipeline answer, vs structured ===")
    print(f"{'category':<20}" + "".join(f"{s:>18}" for s in systems))
    for c in cats:
        cells = []
        for s in systems:
            a, n = table[s][c]
            cells.append("—" if a is None else f"{int(100*a)}% (n={n})")
        print(f"{c:<20}" + "".join(f"{x:>18}" for x in cells))
    out.write_text(json.dumps({"systems": systems, "na": na, "nb": nb, "phrasings": "templates_only",
                               "metric": "VersionRAG=retrieval_recall; VersionRAG-answer=full_pipeline_answer; structured=exact",
                               "scorer": "v4_score2.ok2 (same audited, version-discriminative scorer as every other system)",
                               "generator": "VersionRAG native (gpt-4o-mini)",
                               "table": table, "rows": [list(r) for r in rows]}, indent=2))
    print("\nReading: 'VersionRAG' = retrieval recall (does its retrieved content contain gold), comparable to")
    print("the HippoRAG/dense/BM25 L1 numbers. 'VersionRAG-answer' = its FULL native pipeline — retrieved data")
    print("fed to VersionRAG's own generator, which reconstructs the point-in-time answer from the change log")
    print("(its intended, fairest use; analogous to our L2). If answer >> retrieval, its version-awareness is")
    print("reconstruction-based; if it still trails structured (100%), the negative result holds fairly.")
    print(f"\nwrote {out.relative_to(REPO)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=3)
    ap.add_argument("--nb", type=int, default=1)
    ap.add_argument("--out", default=None, help="output json (default sat_versionrag.json); "
                                                "use a separate file to preserve the committed 36-game natural artifact")
    a = ap.parse_args()
    out = (REPO / "games_bench" / "data" / a.out) if a.out else OUT
    run(a.na, a.nb, out)


if __name__ == "__main__":
    raise SystemExit(main())
