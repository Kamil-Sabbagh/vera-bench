#!/usr/bin/env python3
"""Driver to run HippoRAG 2's ACTUAL pipeline (vendored code) with deepseek-chat + local e5-large embed.

Same-ruler ECT-QA mode: HippoRAG builds its OpenIE entity KG + PPR retrieval over the SAME 1200/100
tiktoken chunks the other harness modes see; the answer is generated in the driver with the harness's
READER_SYS over the top-5 retrieved passages (reader parity — HippoRAG's own rag_qa uses a MuSiQue
few-shot short-answer prompt, wrong ruler for ECT-QA's fact-level judge). LLM = deepseek-chat via
HippoRAG's own llm_base_url override (OpenAI quota exhausted); embeddings = a minimal
BaseEmbeddingModel adapter over sentence-transformers e5-large-v2 (prefix-aware, normalized).

Smoke:  .venv/bin/python scripts/hipporag_run.py --smoke     # build on Crocs docs + 1 query
"""
from __future__ import annotations
import os, sys, argparse, gzip, json, shutil, types
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "external_benchmarks" / "HippoRAG" / "src"))

# stub UNUSED offline backends (vllm/outlines) so HippoRAG's eager import chain passes on macOS
for _n in ["vllm", "outlines", "outlines.generate", "outlines.models", "outlines.samplers"]:
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["vllm"].SamplingParams = object; sys.modules["vllm"].LLM = object
sys.modules["outlines"].generate = sys.modules["outlines.generate"]
sys.modules["outlines"].models = sys.modules["outlines.models"]

# deepseek credentials = the same client the shared judge uses; HippoRAG's CacheOpenAI builds
# OpenAI(base_url=llm_base_url) and takes the key from env -> point OPENAI_API_KEY at deepseek.
from games_bench.v3_rag import _judge_client
_CLI, _MODEL, _NAME = _judge_client()
assert _NAME == "deepseek", "DEEPSEEK_API_KEY missing (OpenAI quota is exhausted; deepseek required)"
DEEPSEEK_BASE = str(_CLI.base_url).rstrip("/")
os.environ["OPENAI_API_KEY"] = _CLI.api_key

E5 = "intfloat/e5-large-v2"
_HIPPO_CLS = None


def _hippo_class():
    """Import hipporag LAZILY (its embedding base spins up a multiprocessing.Manager at import;
    at module top-level, macOS spawn re-imports this script as __main__ and recurses) and inject
    our e5 adapter into its module-level embedding factory. Returns the HippoRAG class."""
    global _HIPPO_CLS
    if _HIPPO_CLS is not None:
        return _HIPPO_CLS
    import hipporag.HippoRAG  # noqa: F401  (ensure the submodule is imported)
    from hipporag import HippoRAG
    from hipporag.embedding_model.base import BaseEmbeddingModel, EmbeddingConfig
    # NB: hipporag/__init__ does `from .HippoRAG import HippoRAG`, which shadows the submodule name
    # on the package -> reach the real module object through sys.modules, not attribute access.
    _hippo_mod = sys.modules["hipporag.HippoRAG"]

    class E5LocalEmbeddingModel(BaseEmbeddingModel):
        """sentence-transformers e5-large-v2 behind HippoRAG's BaseEmbeddingModel interface.
        e5 is prefix-asymmetric: stored content (chunks/entities/facts, via EmbeddingStore's bare
        batch_encode) gets "passage: "; query-time encodes — which HippoRAG marks by passing a
        non-empty NV-Embed-style `instruction` kwarg — get "query: ". Always L2-normalized."""
        def __init__(self, global_config=None, embedding_model_name: str = E5) -> None:
            super().__init__(global_config=global_config)
            from sentence_transformers import SentenceTransformer
            self.embedding_model_name = embedding_model_name
            self.embedding_dim = 1024
            self.embedding_config = EmbeddingConfig.from_dict({"norm": True})
            self.model = SentenceTransformer(embedding_model_name)

        def batch_encode(self, texts, **kwargs):
            if isinstance(texts, str):
                texts = [texts]
            pre = "query: " if kwargs.get("instruction") else "passage: "
            v = self.model.encode([pre + t for t in texts], batch_size=32,
                                  normalize_embeddings=True, show_progress_bar=len(texts) > 256)
            return np.asarray(v, dtype=np.float32)

    # inject: HippoRAG.__init__ resolves the embedding class through this module-level factory
    _hippo_mod._get_embedding_model_class = lambda embedding_model_name=E5: E5LocalEmbeddingModel
    _HIPPO_CLS = HippoRAG
    return HippoRAG

# harness chunking parity (tgrag_ectqa_eval.py build_chunks: tiktoken cl100k, 1200/100)
import tiktoken
_TIK = tiktoken.get_encoding("cl100k_base")
CHUNK_SIZE, OVERLAP = 1200, 100

# harness reader prompt (tgrag_ectqa_eval.py READER_SYS), contexts numbered [1]..[k]
READER_SYS = ("You're a helpful assistant. Below is the knowledge you know:\n{content}\n---\n"
              "If you don't know the answer or the provided knowledge does not contain sufficient information, "
              "just say so. Do not make anything up. Do not include information where the supporting evidence "
              "is not provided. Answer concisely.")


def _chunk(text):
    toks = _TIK.encode(text or "")
    out, i = [], 0
    while i < len(toks):
        out.append(_TIK.decode(toks[i:i + CHUNK_SIZE]))
        if i + CHUNK_SIZE >= len(toks):
            break
        i += CHUNK_SIZE - OVERLAP
    return out


def build(working_dir, docs, fresh=True):
    """docs: list of {title, doc}. Chunks to 1200/100, prepends the title (company+quarter cue) to
    each chunk, and runs HippoRAG's index (OpenIE via deepseek -> entity KG). fresh=False resumes:
    HippoRAG reloads its parquet stores / openie json / graph pickle and only processes new chunks."""
    wd = Path(working_dir)
    if fresh and wd.exists():
        shutil.rmtree(wd)
    h = _hippo_class()(save_dir=str(wd), llm_model_name=_MODEL, llm_base_url=DEEPSEEK_BASE,
                       embedding_model_name=E5)
    passages = [f"{d['title']}\n{c}" for d in docs for c in _chunk(d["doc"])]
    print(f"HippoRAG indexing {len(passages)} chunks from {len(docs)} docs...", flush=True)
    h.index(docs=passages)
    return h


def query(h, question, k=5):
    """HippoRAG retrieval (fact rerank + PPR) top-k, then deepseek QA with the harness reader."""
    sols = h.retrieve(queries=[question], num_to_retrieve=k)
    ps = list(sols[0].docs)
    content = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(ps)) or "(none)"
    r = _CLI.chat.completions.create(model=_MODEL, temperature=0.0, max_tokens=400, timeout=120,
        messages=[{"role": "system", "content": READER_SYS.format(content=content)},
                  {"role": "user", "content": question}])
    return (r.choices[0].message.content or "").strip()


def _ectqa_docs(companies=None):
    """[{title, doc}] from ECT-QA base corpus; title encodes company+quarter (temporal cue)."""
    corpus = REPO / "external_benchmarks" / "Temporal-GraphRAG" / "ect-qa" / "corpus" / "base.jsonl.gz"
    out = []
    for line in gzip.open(corpus, "rt"):
        d = json.loads(line)
        if companies and d["company_name"] not in companies:
            continue
        title = f"{d['company_name']} — {d['year']} {str(d['quarter']).upper()} earnings call"
        out.append({"title": title, "doc": (d["cleaned_content"] or "")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="rebuild the smoke index from scratch")
    a = ap.parse_args()
    if a.smoke:
        wd = REPO / "external_benchmarks" / "_hipporag_smoke"
        docs = _ectqa_docs(companies=["Crocs, Inc."])
        print(f"building HippoRAG index on {len(docs)} docs (deepseek-chat + e5-large-v2)...", flush=True)
        h = build(wd, docs, fresh=a.fresh)
        q = "What was Crocs' revenue in the first quarter of 2020?"
        print("build OK. querying...", flush=True)
        print(f"\nQ: {q}\nA: {query(h, q)}")


if __name__ == "__main__":
    raise SystemExit(main())
