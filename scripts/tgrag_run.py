#!/usr/bin/env python3
"""Driver to run TG-RAG's ACTUAL pipeline (their code) with our free Qwen (chat) + local MiniLM (embed).

Constructs their TemporalGraphRAG directly: best/cheap model funcs -> OpenAI-completion pointed at our
Qwen proxy (localhost:4000, Qwen3-235B); embedding_func -> local MiniLM (no OpenAI needed). Used for:
  * ECT-QA same-harness three-way (naive/vaware/GRAPH under one judge)
  * Direction B: TG-RAG native on VERA-Bench.

Smoke:  python scripts/tgrag_run.py --smoke     # build on 2 ECT-QA docs + 1 query, validate the chain
"""
from __future__ import annotations
import os, sys, argparse, asyncio, gzip, json, shutil, types
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
TG = REPO / "external_benchmarks" / "Temporal-GraphRAG"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TG))
from dotenv import dotenv_values
_env = dotenv_values(REPO / ".env")

# stub UNUSED backends (we use only the OpenAI-compatible path -> Qwen; + local MiniLM embed)
for _n in ("aioboto3",):
    sys.modules.setdefault(_n, types.ModuleType(_n))

# point their OpenAI-compatible chat client at our free Qwen proxy
QWEN_BASE = os.environ.get("QWEN_BASE_URL", "http://localhost:4000/v1")
QWEN_KEY = os.environ.get("QWEN_API_KEY", "unset")            # supply via env; no key ships in code
QWEN_MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")
os.environ["OPENAI_API_KEY"] = QWEN_KEY            # so any stray get_api_key_for_provider('openai') is satisfied

from tgrag.src.temporal_graphrag import TemporalGraphRAG
from tgrag.src.core import QueryParam
from tgrag.src.build import create_llm_function
from tgrag.src.utils.types import EmbeddingFunc

# local embedder for TG-RAG's graph — configurable via TGRAG_EMBEDDER (default MiniLM; e5-large for a fair run)
_EMB_NAME = os.environ.get("TGRAG_EMBEDDER", "all-MiniLM-L6-v2")
_EMB_DIM = 1024 if "e5-large" in _EMB_NAME.lower() else (768 if "e5-base" in _EMB_NAME.lower() else 384)
_ENC = None
def _encoder():
    global _ENC
    if _ENC is None:
        from games_bench.evaluate import make_encoder
        _ENC = make_encoder(_EMB_NAME)                    # (enc, (qp, pp))
    return _ENC

# e5 is prefix-asymmetric: stored content must use "passage: ", query-time text must use "query: ".
# TG-RAG's EmbeddingFunc doesn't distinguish call sites, so we phase-switch: build() embeds with the
# passage prefix; callers set QUERY_PHASE=True after the graph is ready so query embeddings get the
# query prefix (audit finding C4: the old passage-everywhere behavior handicapped TG-RAG's retrieval).
QUERY_PHASE = False

async def _embed(texts):
    enc, (qp, pp) = _encoder()
    return np.array(enc(list(texts), qp=(qp if QUERY_PHASE else pp)), dtype=np.float32)

EMBED_EF = EmbeddingFunc(embedding_dim=_EMB_DIM, func=_embed, max_token_size=512)


def _reconnect_tunnel():
    import subprocess
    # site-specific tunnel command comes from the environment (release hygiene:
    # no personal endpoints/usernames in code). No-op when unset.
    cmd = os.environ.get("QWEN_TUNNEL_CMD")
    if not cmd:
        print("QWEN_TUNNEL_CMD not set; skipping tunnel reconnect"); return
    subprocess.run("pkill -f 'ssh.*-L 4000:'", shell=True)
    subprocess.run(cmd, shell=True, cwd=str(REPO))


def _backend_conf(backend):
    if backend == "deepseek":                              # reliable, OpenAI-compatible, no tunnel
        from games_bench.v3_rag import _judge_client
        cli, _mdl, _nm = _judge_client()
        return "deepseek-chat", str(cli.base_url).rstrip("/"), cli.api_key
    return QWEN_MODEL, QWEN_BASE, QWEN_KEY                  # free but tunnel can drop


def _resilient(func, backend):
    from openai import APIConnectionError, APITimeoutError, InternalServerError
    async def wrapped(*a, **k):
        for attempt in range(6):
            try:
                return await func(*a, **k)
            except (APIConnectionError, APITimeoutError, InternalServerError):
                if backend == "qwen":
                    _reconnect_tunnel()
                await asyncio.sleep(min(2 ** attempt * 3, 30))
        return await func(*a, **k)
    return wrapped


def make_graph(working_dir, backend="deepseek", enable_naive=True):
    """TemporalGraphRAG wired to a resilient chat backend (deepseek|qwen) + local MiniLM embed."""
    model, base, key = _backend_conf(backend)
    func = _resilient(create_llm_function("openai", model, api_key=key, base_url=base), backend)
    return TemporalGraphRAG(
        working_dir=str(working_dir),
        chunk_token_size=1200, chunk_overlap_token_size=100,
        embedding_func=EMBED_EF,
        best_model_func=func, cheap_model_func=func,
        enable_local=True, enable_naive_rag=enable_naive,
        enable_community_summary=True, always_create_working_dir=True,
        enable_llm_cache=True,
    )


def build(working_dir, docs, backend="deepseek", fresh=True):
    """docs: list of {title, doc}. Builds the temporal graph (async ainsert)."""
    global QUERY_PHASE
    wd = Path(working_dir)
    if fresh and wd.exists():
        shutil.rmtree(wd)
    g = make_graph(wd, backend=backend)
    QUERY_PHASE = False                                   # store content: passage prefix
    asyncio.run(g.ainsert(docs))
    QUERY_PHASE = True                                    # everything after build is query-time
    return g


def query(g, question, mode="local", response_type=None):
    """response_type overrides TG-RAG's QueryParam default ("Multiple Paragraphs") — it is a
    free-form string interpolated into their answer prompt's "---Target response length and
    format---" section (tgrag/src/core/types.py:84 -> querying.py:2311). Used for response-length
    parity on VERA-Bench (audit C3). NOTE: local mode returns (response, retrieval_details);
    callers must unwrap. Default (None) keeps the historical ECT-QA behavior byte-identical."""
    param = QueryParam(mode=mode)
    if response_type is not None:
        param.response_type = response_type
    return g.query(question, param=param)


def _ectqa_docs(n=None, companies=None):
    """Return [{title, doc}] from ECT-QA base corpus. title encodes company+quarter (temporal cue)."""
    corpus = TG / "ect-qa" / "corpus" / "base.jsonl.gz"
    out = []
    for line in gzip.open(corpus, "rt"):
        d = json.loads(line)
        if companies and d["company_name"] not in companies:
            continue
        title = f"{d['company_name']} — {d['year']} {str(d['quarter']).upper()} earnings call"
        out.append({"title": title, "doc": (d["cleaned_content"] or "")})
        if n and len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backend", default="deepseek", choices=["deepseek", "qwen"])
    a = ap.parse_args()
    if a.smoke:
        wd = REPO / "external_benchmarks" / "_tgrag_smoke"
        docs = _ectqa_docs(companies=["Crocs, Inc."])           # all Crocs quarters -> a real answerable Q
        print(f"building TG-RAG graph on {len(docs)} docs (backend={a.backend} + MiniLM embed)...", flush=True)
        g = build(wd, docs, backend=a.backend)
        print("build OK. querying...", flush=True)
        q = "What was Crocs' revenue in the first quarter of 2020?"
        for mode in ("naive", "local"):
            try:
                ans = query(g, q, mode=mode)
                print(f"\n[{mode}] {str(ans)[:400]}")
            except Exception as e:
                import traceback; print(f"[{mode}] ERROR {type(e).__name__}: {e}"); traceback.print_exc()


if __name__ == "__main__":
    raise SystemExit(main())
