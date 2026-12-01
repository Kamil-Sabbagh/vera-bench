#!/usr/bin/env python3
"""Tier-2: run VersionRAG (the version-AWARE specialist, real vendored code) on the games corpus.

Infra (all local/API, no blocked HF download): Neo4j (running container, bolt :7688) + milvus-lite
(file) + OpenAI LLM/te3-small. Feeds VersionRAG our per-version edition files (corpus_files/<game>/v*.md);
its LLM extracts version/attributes -> builds the version graph (Neo4j) + content/change vectors (Milvus).

We score VersionRAG's RETRIEVED content against our gold unit: a point-in-time/change question is a HIT
if a retrieved chunk at the gold version contains the gold rule's text (substring) -> "did the version-aware
specialist retrieve the right versioned content?". Compared to ours-routed on the same game/questions.

Unused offline/groq backends are stubbed in sys.modules (we use the OpenAI path only -> faithful).
"""
from __future__ import annotations
import argparse, json, os, re, sys, types, shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VR_SRC = REPO / "external_benchmarks" / "VersionRAG" / "src"

# env: Neo4j (running container) + OpenAI
from dotenv import dotenv_values
_env = dotenv_values(REPO / ".env")
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")
os.environ.setdefault("NEO4J_USER", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", "construction123")
os.environ["OPENAI_API_KEY"] = _env.get("OPENAI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")

# stub UNUSED backends (we use LLM_MODE='openai') so the eager import chain passes — no behavior change
for _n in ["lmstudio", "groq", "neo4j_graphrag", "neo4j_graphrag.llm"]:
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["groq"].Groq = object
sys.modules["neo4j_graphrag.llm"].LLMInterface = object
sys.modules["neo4j_graphrag.llm"].LLMResponse = object
# stub the unused GROQ LLM backend module so its body (needs neo4j_graphrag) never runs
_g = types.ModuleType("util.groq_llm_client"); _g.GROQLLM = object
sys.modules["util.groq_llm_client"] = _g

sys.path.insert(0, str(VR_SRC))


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-index", type=int, default=0, help="which single game to run (cost control)")
    ap.add_argument("--limit-q", type=int, default=0, help="cap #questions (0=all for the game)")
    args = ap.parse_args()

    # fresh Milvus file (avoid stale collections); set BEFORE importing base_indexer
    import util.constants as C
    dbdir = REPO / "games_bench" / "data" / "versionrag_db"; dbdir.mkdir(parents=True, exist_ok=True)
    C.MILVUS_DB_PATH = str(dbdir / f"milvus_{os.getpid()}.db")   # fresh per run (avoid milvus-lite file lock)

    from games_bench.core import load_corpus
    corpus = load_corpus(REPO / "games_bench" / "data" / "corpus.json")
    game = corpus.games[args.game_index]
    files_dir = REPO / "games_bench" / "data" / "corpus_files" / game
    data_files = sorted(str(p) for p in files_dir.glob("v*.md"))  # per-version editions (v0..v5)
    print(f"VersionRAG on game '{game}': {len(data_files)} edition files -> {C.MILVUS_DB_PATH}", flush=True)

    # ---- index (real VersionRAG pipeline: attributes + clustering + Neo4j graph + Milvus vectors) ----
    from indexing.versionrag_indexer import VersionRAGIndexer
    idx = VersionRAGIndexer()
    idx.index_data(data_files)
    print("VersionRAG indexing complete", flush=True)

    # ---- questions for this game (retrieval-scorable) ----
    items = [it for it in json.loads((REPO / "games_bench" / "data" / "questions.json").read_text())
             if it["game"] == game and it["gtype"] in ("point_in_time", "change_explicit")]
    if args.limit_q:
        items = items[:args.limit_q]

    from retrieval.versionrag_retriever import VersionRAGRetriever
    retr = VersionRAGRetriever()

    hits_ver = hits_node = 0
    for it in items:
        gold_uid = it["gold_uids"][0]; gv = it["version"]
        gold_text = norm(corpus.at(gv).render(gold_uid))
        try:
            rd = retr.retrieve(it["query"])
        except Exception as e:
            print(f"  retrieve error: {type(e).__name__} {str(e)[:80]}"); continue
        chunks = getattr(rd, "chunks", None) or []
        versions = getattr(rd, "versions", None) or []
        if isinstance(chunks, str):  # versions/changes mode returned a blob
            chunks, versions = [chunks], [""]
        if os.environ.get("VR_DEBUG"):
            print(f"\n[Q] {it['query']}\n  GOLD(v{gv} {gold_uid}): {gold_text[:80]}")
            for c, v in zip(chunks[:3], (versions + [''] * 9)):
                print(f"  RET(v{v}): {norm(c)[:90]}")
        node = ver = False
        for c, v in zip(chunks, versions + [""] * (len(chunks) - len(versions))):
            nc = norm(c)
            # node-hit: gold rule text overlaps a retrieved chunk
            if gold_text[:60] and gold_text[:60] in nc:
                node = True
                if str(gv) in str(v):  # right edition too
                    ver = True
        hits_node += int(node); hits_ver += int(ver)

    n = len(items)
    print("\n" + "=" * 70)
    print(f"VersionRAG (real code) on game '{game}', n={n} (point_in_time + change_explicit)")
    print(f"  node-hit (gold rule text in retrieved content): {100*hits_node/n:.1f}%")
    print(f"  exact-version (right edition too):               {100*hits_ver/n:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    raise SystemExit(main())
