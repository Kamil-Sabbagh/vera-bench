#!/usr/bin/env python3
"""Feasibility spike: run OUR retrieval approach on LegalBench-RAG (mini).

Purpose (retrieval-validity test, NOT the temporal claim): show our pipeline
can recover relevant text on a STANDARD external legal-IR benchmark, and isolate
the contribution of our hierarchical doc-context BOOST by comparing it against
flat dense retrieval **using the identical embedding model and identical
chunks**. This is the honest comparison — absolute recall depends on the
embedding model (ours is a small multilingual MiniLM, weaker than the paper's
large English embedders), so what we report is the *relative* lift from the
hierarchy, plus absolute numbers for reference.

Metric: the official LegalBench-RAG char-level precision/recall (see
legalbenchrag/run_benchmark.py): for the top-k retrieved spans,
  precision = (retrieved chars overlapping any gold span) / (retrieved chars)
  recall    = (gold chars covered by retrieved spans)      / (gold chars)
averaged over queries (equal weight per dataset, like their benchmark.py).

Data layout (downloaded from the LegalBench-RAG Dropbox, gitignored):
  data/legalbench_rag/corpus/<dataset>/<file>.txt
  data/legalbench_rag/benchmarks/<dataset>.json   (tests: [{query, snippets:[{file_path, span}]}])

Usage:
  .venv/bin/python3 scripts/legalbench_rag_spike.py                 # mini (194/dataset)
  .venv/bin/python3 scripts/legalbench_rag_spike.py --per-bench 50  # faster
  .venv/bin/python3 scripts/legalbench_rag_spike.py --chunk-size 800 --alpha 0.15
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "legalbench_rag"
CORPUS = DATA / "corpus"
BENCH = DATA / "benchmarks"
DATASETS = ["privacy_qa", "contractnli", "maud", "cuad"]
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # the model our СП system uses


# ── sampling (mirror legalbenchrag/benchmark.py: cap per dataset, sort by doc) ──

def load_mini_tests(per_bench: int) -> list[dict]:
    tests = []
    for ds in DATASETS:
        b = json.loads((BENCH / f"{ds}.json").read_text())
        t = b["tests"]
        if len(t) > per_bench:
            # sort by a per-file-path random key → fewest distinct documents
            t = sorted(t, key=lambda x: (random.seed(x["snippets"][0]["file_path"]),
                                         random.random())[1])[:per_bench]
        for x in t:
            x["dataset"] = ds
        tests.extend(t)
    return tests


# ── OpenAI embedding backend (the paper's embedder: text-embedding-3-large) ──

def _make_openai_encoder(model_name: str):
    """Return encode(texts)->np.ndarray (L2-normalised) using the OpenAI API.

    Reads OPENAI_API_KEY (+ optional OPENAI_BASE_URL) from env/.env. Batches
    requests and retries transiently. Used for a same-embedder comparison with
    the LegalBench-RAG paper (text-embedding-3-large)."""
    import os
    import time
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except Exception:
        pass
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY not set — add it to .env to use the OpenAI embedder.")
    client = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL") or None)

    def encode(texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        B = 256  # OpenAI accepts many inputs per call
        for i in range(0, len(texts), B):
            batch = [t.replace("\n", " ")[:8000] for t in texts[i:i + B]]
            for attempt in range(5):
                try:
                    resp = client.embeddings.create(model=model_name, input=batch)
                    out.extend(d.embedding for d in resp.data)
                    break
                except Exception as e:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
            print(f"  embedded {min(i + B, len(texts))}/{len(texts)}", end="\r", flush=True)
        arr = np.asarray(out, dtype=np.float32)
        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        print()
        return arr
    return encode


# ── embedder prefixes (retrieval models need query/passage instructions) ─────
# e5 → "query: " / "passage: ";  bge-en → query instruction, no passage prefix.

def model_prefixes(model_name: str) -> tuple[str, str]:
    m = model_name.lower()
    if "e5" in m:
        return "query: ", "passage: "
    if "bge" in m and ("-en" in m or "bge-large" in m or "bge-base" in m or "bge-small" in m):
        return "Represent this sentence for searching relevant passages: ", ""
    return "", ""  # MiniLM and others: no prefix


# ── chunking: recursive split on natural boundaries, with overlap ────────────
# Smaller, boundary-aware chunks lift precision (gold spans are small) without
# cutting mid-sentence. Identical chunks are used by both retrieval variants.

_SPLIT_SEPS = ["\n\n", "\n", ". ", " "]


def chunk_document(text: str, size: int, overlap: int = 0) -> list[tuple[int, int]]:
    """Return [(start, end)] char spans (~size, recursive boundary-aware)."""
    def _split(start: int, end: int, depth: int) -> list[tuple[int, int]]:
        if end - start <= size:
            return [(start, end)]
        if depth < len(_SPLIT_SEPS):
            sep = _SPLIT_SEPS[depth]
            # break the [start,end) window into pieces on this separator, then
            # greedily pack pieces up to `size`, recursing on over-long pieces.
            seg = text[start:end]
            pieces, pos = [], 0
            for part in seg.split(sep):
                p0 = start + pos
                p1 = p0 + len(part)
                pieces.append((p0, p1))
                pos += len(part) + len(sep)
            out, cur0, cur1 = [], None, None
            for (a, b) in pieces:
                if cur0 is None:
                    cur0, cur1 = a, b
                elif b - cur0 <= size:
                    cur1 = b
                else:
                    out += (_split(cur0, cur1, depth + 1) if cur1 - cur0 > size
                            else [(cur0, cur1)])
                    cur0, cur1 = a, b
            if cur0 is not None:
                out += (_split(cur0, cur1, depth + 1) if cur1 - cur0 > size
                        else [(cur0, cur1)])
            return out
        # no more separators → hard windows
        return [(i, min(i + size, end)) for i in range(start, end, size)]

    spans = [(a, b) for (a, b) in _split(0, len(text), 0) if b > a]
    if overlap > 0:  # extend each chunk's start left by `overlap` for context
        spans = [(max(0, a - overlap), b) for (a, b) in spans]
    return spans


# ── official char-level metric (port of run_benchmark.py) ────────────────────

def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def precision_recall(retrieved: list[dict], gold: list[dict]) -> tuple[float, float]:
    # group gold spans by file
    gold_by_file: dict[str, list[tuple[int, int]]] = {}
    for g in gold:
        gold_by_file.setdefault(g["file_path"], []).append(tuple(g["span"]))
    # precision: retrieved chars that hit gold / retrieved chars
    ret_total = sum(s["span"][1] - s["span"][0] for s in retrieved)
    ret_hit = 0
    for s in retrieved:
        for gs in gold_by_file.get(s["file_path"], []):
            ret_hit += _overlap(tuple(s["span"]), gs)
    precision = (ret_hit / ret_total) if ret_total else 0.0
    # recall: gold chars covered by retrieved / gold chars
    gold_total = sum(g["span"][1] - g["span"][0] for g in gold)
    ret_by_file: dict[str, list[tuple[int, int]]] = {}
    for s in retrieved:
        ret_by_file.setdefault(s["file_path"], []).append(tuple(s["span"]))
    gold_hit = 0
    for g in gold:
        for rs in ret_by_file.get(g["file_path"], []):
            gold_hit += _overlap(tuple(g["span"]), rs)
    recall = (gold_hit / gold_total) if gold_total else 0.0
    return precision, recall


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-bench", type=int, default=194, help="tests per dataset (mini=194)")
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.15, help="doc-boost weight (our hierarchical signal)")
    ap.add_argument("--model", default=MODEL_NAME,
                    help="sentence-transformers model (e.g. intfloat/e5-large-v2, BAAI/bge-large-en-v1.5)")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    args = ap.parse_args()
    q_prefix, p_prefix = model_prefixes(args.model)

    print(f"Loading mini benchmark ({args.per_bench}/dataset)…", flush=True)
    tests = load_mini_tests(args.per_bench)
    used_files = sorted({s["file_path"] for t in tests for s in t["snippets"]})
    print(f"  {len(tests)} queries over {len(used_files)} documents", flush=True)

    # Chunk only the used documents (mini = fewest docs)
    print("Chunking + reading documents…", flush=True)
    chunks: list[dict] = []           # {file_path, span, text, doc_ix}
    doc_ix_of: dict[str, int] = {}
    for fp in used_files:
        text = (CORPUS / fp).read_text(errors="ignore")
        di = doc_ix_of.setdefault(fp, len(doc_ix_of))
        for (a, b) in chunk_document(text, args.chunk_size, args.overlap):
            chunks.append({"file_path": fp, "span": [a, b], "text": text[a:b], "doc_ix": di})
    n_docs = len(doc_ix_of)
    print(f"  {len(chunks)} chunks across {n_docs} docs", flush=True)

    print(f"Encoding chunks ({args.model})…", flush=True)
    # Two backends:
    #   - sentence-transformers (local, e.g. e5-large-v2, MiniLM)
    #   - OpenAI API:  --model openai:text-embedding-3-large  (the paper's embedder)
    #     reads OPENAI_API_KEY (+ optional OPENAI_BASE_URL) from env/.env.
    if args.model.startswith("openai:"):
        encode = _make_openai_encoder(args.model.split(":", 1)[1])
    else:
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(args.model)
        def encode(texts: list[str]) -> np.ndarray:
            return st_model.encode(texts, batch_size=128, convert_to_numpy=True,
                                   normalize_embeddings=True,
                                   show_progress_bar=True).astype(np.float32)

    chunk_embs = encode([p_prefix + c["text"] for c in chunks])
    chunk_doc_ix = np.array([c["doc_ix"] for c in chunks], dtype=np.int32)

    # Document embedding = char-weighted mean-pool of its chunks (our pooling), renormalised.
    doc_embs = np.zeros((n_docs, chunk_embs.shape[1]), dtype=np.float32)
    doc_w = np.zeros(n_docs, dtype=np.float32)
    for i, c in enumerate(chunks):
        w = max(1.0, c["span"][1] - c["span"][0])
        doc_embs[c["doc_ix"]] += w * chunk_embs[i]
        doc_w[c["doc_ix"]] += w
    doc_embs /= np.maximum(doc_w[:, None], 1e-6)
    dn = np.linalg.norm(doc_embs, axis=1, keepdims=True); dn[dn == 0] = 1.0
    doc_embs /= dn

    print("Querying (flat vs hierarchical, same model/chunks)…", flush=True)
    q_embs = encode([q_prefix + t["query"] for t in tests])

    from collections import defaultdict
    # results[variant][k][dataset] = list of (precision, recall)
    results: dict = {v: {k: defaultdict(list) for k in args.ks} for v in ("flat", "hier")}
    maxk = max(args.ks)
    for qi, t in enumerate(tests):
        qv = q_embs[qi]
        flat_score = chunk_embs @ qv                                  # cosine
        hier_score = flat_score + args.alpha * (doc_embs @ qv)[chunk_doc_ix]  # + α·doc_cos
        for variant, score in (("flat", flat_score), ("hier", hier_score)):
            order = np.argsort(-score)[:maxk]
            for k in args.ks:
                retrieved = [{"file_path": chunks[int(i)]["file_path"],
                              "span": chunks[int(i)]["span"]} for i in order[:k]]
                p, r = precision_recall(retrieved, t["snippets"])
                results[variant][k][t["dataset"]].append((p, r))

    # Average per dataset, then equal-weight across datasets (like benchmark.py)
    def agg(variant: str, k: int, idx: int) -> float:
        per_ds = []
        for ds in DATASETS:
            vals = [pr[idx] for pr in results[variant][k][ds]]
            if vals:
                per_ds.append(sum(vals) / len(vals))
        return sum(per_ds) / len(per_ds) if per_ds else 0.0

    print("\n" + "=" * 60)
    print(f"LegalBench-RAG (mini, {len(tests)} q) — model={args.model}, "
          f"chunk={args.chunk_size}, overlap={args.overlap}, α={args.alpha}")
    print("=" * 60)
    print(f"{'k':>4} | {'flat recall':>12} {'hier recall':>12} | "
          f"{'flat prec':>10} {'hier prec':>10}")
    print("-" * 60)
    for k in args.ks:
        print(f"{k:>4} | {agg('flat',k,1):>12.3f} {agg('hier',k,1):>12.3f} | "
              f"{agg('flat',k,0):>10.3f} {agg('hier',k,0):>10.3f}")
    print("\nrecall = gold chars covered / gold chars;  prec = retrieved chars on-target / retrieved chars")
    print("hier = flat + α·(doc-context cosine boost) — our hierarchical signal, same model+chunks.")

    # Per-dataset recall@maxk (hier) — to compare directly with the paper's table.
    kk = max(args.ks)
    print(f"\nPer-dataset recall@{kk} (hier) vs paper (text-embedding-3-large + RCTS, no reranker):")
    paper_recall_64 = {"privacy_qa": 0.842, "contractnli": 0.617, "maud": 0.283, "cuad": 0.747}
    for ds in DATASETS:
        vals = [pr[1] for pr in results["hier"][kk][ds]]
        ours = sum(vals) / len(vals) if vals else 0.0
        ref = paper_recall_64.get(ds)
        ref_s = f"{ref:.3f}" if ref is not None and kk == 64 else "—"
        print(f"  {ds:<12} ours={ours:.3f}   paper@64={ref_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
