#!/usr/bin/env python3
"""Driver to run LightRAG (lightrag-hku, their code) as a fairly-represented graph-RAG baseline.

Mirrors scripts/tgrag_run.py so all graph systems share one ruler: chat LLM -> deepseek
(OpenAI-compatible), embeddings -> LOCAL e5-large (1024-dim, query:/passage: prefixes,
phase-switched). Chunking: we request 1200/100 (parity with flat modes and TG-RAG), but
LightRAG correctly re-splits to fit the embedder's 512-token cap -> ACTUAL chunks ~390
tokens (measured mean 391, max 516, n=3845). Disclosed in the fairness notes: each system
manages its own retrieval granularity/budget; TG-RAG instead truncates at embed time.

Smoke:  python scripts/lightrag_run.py --smoke     # build on Crocs docs + 1 query, validate the chain
"""
from __future__ import annotations
import os, sys, argparse, asyncio, gzip, json, shutil
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.kg.shared_storage import initialize_pipeline_status

# local embedder — same as the harness/tgrag: e5-large unless overridden
_EMB_NAME = os.environ.get("TGRAG_EMBEDDER", "intfloat/e5-large-v2")
_EMB_DIM = 1024 if "e5-large" in _EMB_NAME.lower() else (768 if "e5-base" in _EMB_NAME.lower() else 384)
_ENC = None
def _encoder():
    global _ENC
    if _ENC is None:
        from games_bench.evaluate import make_encoder
        _ENC = make_encoder(_EMB_NAME)                    # (enc, (qp, pp))
    return _ENC

# e5 is prefix-asymmetric (see tgrag_run.py, audit fix C4): passage prefix during build,
# query prefix once QUERY_PHASE is set by build()/the caller.
QUERY_PHASE = False

async def _embed(texts):
    enc, (qp, pp) = _encoder()
    return np.array(enc(list(texts), qp=(qp if QUERY_PHASE else pp)), dtype=np.float32)

EMBED_EF = EmbeddingFunc(embedding_dim=_EMB_DIM, max_token_size=512, func=_embed)


def _deepseek_conf():
    from games_bench.v3_rag import _judge_client
    cli, _mdl, _nm = _judge_client()
    return "deepseek-chat", str(cli.base_url).rstrip("/"), cli.api_key


async def _llm(prompt, system_prompt=None, history_messages=[], **kw):
    model, base, key = _deepseek_conf()
    kw.pop("hashing_kv", None); kw.pop("keyword_extraction", None)
    for attempt in range(5):
        try:
            return await openai_complete_if_cache(model, prompt, system_prompt=system_prompt,
                                                  history_messages=history_messages,
                                                  base_url=base, api_key=key, **kw)
        except Exception:
            if attempt == 4:
                raise
            await asyncio.sleep(2 ** attempt * 3)


# LightRAG binds async locks/queues to the event loop they're created on; using asyncio.run() per call
# spawns a new loop each time and the locks fail ("bound to a different event loop"). So we hold ONE loop
# for the driver's whole lifetime and run every coroutine on it.
_LOOP = None
def _loop():
    global _LOOP
    if _LOOP is None:
        _LOOP = asyncio.new_event_loop()
        asyncio.set_event_loop(_LOOP)
    return _LOOP


def make_graph(working_dir):
    rag = LightRAG(working_dir=str(working_dir),
                   chunk_token_size=1200, chunk_overlap_token_size=100,
                   embedding_func=EMBED_EF, llm_model_func=_llm)
    async def _init():
        await rag.initialize_storages()
        await initialize_pipeline_status()
    _loop().run_until_complete(_init())
    return rag


def build(working_dir, docs, fresh=True):
    """docs: list of {title, doc}. Indexes title+text (title carries the temporal cue, matching
    TG-RAG's chunker and the harness's vtext mode)."""
    global QUERY_PHASE
    wd = Path(working_dir)
    if fresh and wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)
    rag = make_graph(wd)
    QUERY_PHASE = False
    texts = [f"{d['title']}\n\n{d['doc']}" for d in docs]
    _loop().run_until_complete(rag.ainsert(texts))
    QUERY_PHASE = True
    return rag


def query(rag, question, mode="hybrid"):
    return _loop().run_until_complete(rag.aquery(question, param=QueryParam(mode=mode)))


def _ectqa_docs(companies=None, limit=0):
    corpus = REPO / "external_benchmarks" / "Temporal-GraphRAG" / "ect-qa" / "corpus" / "base.jsonl.gz"
    out = []
    for line in gzip.open(corpus, "rt"):
        d = json.loads(line)
        if companies and d["company_name"] not in companies:
            continue
        out.append({"title": f"{d['company_name']} — {d['year']} {str(d['quarter']).upper()} earnings call",
                    "doc": (d["cleaned_content"] or "")})
        if limit and len(out) >= limit:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        wd = REPO / "external_benchmarks" / "_lightrag_smoke"
        docs = _ectqa_docs(companies=["Crocs, Inc."])
        print(f"building LightRAG graph on {len(docs)} docs (deepseek + {_EMB_NAME})...", flush=True)
        rag = build(wd, docs)
        print("build OK. querying...", flush=True)
        q = "What was Crocs' revenue in the first quarter of 2020?"
        for mode in ("hybrid", "local"):
            try:
                print(f"\n[{mode}] {str(query(rag, q, mode=mode))[:400]}")
            except Exception as e:
                import traceback; print(f"[{mode}] ERROR {type(e).__name__}: {e}"); traceback.print_exc()


if __name__ == "__main__":
    raise SystemExit(main())
