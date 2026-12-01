#!/usr/bin/env python3
"""Run OUR retriever on MLEB (Massive Legal Embedding Benchmark) regulatory sub-track.

Goal (architecture delta + placement): compute NDCG@10 with our embedding model
two ways on the SAME data — (flat) embed the whole doc (MiniLM truncates long
docs at ~512 chars) vs (hier) our chunk-level scoring with a doc-context boost,
doc_score = max_chunk(chunk·q) + α·(doc·q). The delta isolates our hierarchical
signal; the absolute number places us on the MLEB leaderboard
(SOTA: Voyage 3 Large 85.7 / Kanon 2 86.0 overall NDCG@10; Kanon 2 regulatory 91.5).

MLEB datasets are BEIR/MTEB-format (configs: corpus {_id,title,text}; queries
{_id,text}; default/test qrels {query-id,corpus-id,score}).

Usage:
  .venv/bin/python3 scripts/mleb_retrieval_eval.py --dataset isaacus/australian-tax-guidance-retrieval
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
_SEPS = ["\n\n", "\n", ". ", " "]


def chunk(text: str, size: int = 500) -> list[str]:
    def _split(s: str, depth: int) -> list[str]:
        if len(s) <= size:
            return [s]
        if depth < len(_SEPS):
            parts, out, cur = s.split(_SEPS[depth]), [], ""
            for p in parts:
                if len(cur) + len(p) + len(_SEPS[depth]) <= size:
                    cur = (cur + _SEPS[depth] + p) if cur else p
                else:
                    if cur:
                        out += _split(cur, depth + 1) if len(cur) > size else [cur]
                    cur = p
            if cur:
                out += _split(cur, depth + 1) if len(cur) > size else [cur]
            return out
        return [s[i:i + size] for i in range(0, len(s), size)]
    return [c for c in _split(text, 0) if c.strip()]


def ndcg_at_k(ranked_ids: list[str], rel: dict[str, float], k: int = 10) -> float:
    dcg = 0.0
    for i, cid in enumerate(ranked_ids[:k]):
        g = rel.get(cid, 0.0)
        if g > 0:
            dcg += g / np.log2(i + 2)
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal) if g > 0)
    return (dcg / idcg) if idcg > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="isaacus/australian-tax-guidance-retrieval")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    from datasets import load_dataset
    corpus = load_dataset(args.dataset, "corpus")["corpus"]
    queries = load_dataset(args.dataset, "queries")["queries"]
    qrels_split = load_dataset(args.dataset, "default")
    qrels_rows = qrels_split[list(qrels_split.keys())[0]]

    cid = [c["_id"] for c in corpus]
    ctext = [(c["title"] + "\n" + c["text"]).strip() if c["title"] else c["text"] for c in corpus]
    qid = [q["_id"] for q in queries]
    qtext = [q["text"] for q in queries]
    cidx = {c: i for i, c in enumerate(cid)}
    rel: dict[str, dict[str, float]] = {}
    for r in qrels_rows:
        rel.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = float(r["score"])

    avg_len = np.mean([len(t) for t in ctext])
    print(f"{args.dataset}: {len(corpus)} docs (avg {avg_len:.0f} chars), {len(queries)} queries", flush=True)

    if args.model.startswith("openai:"):  # e.g. openai:text-embedding-3-large (on the MLEB leaderboard)
        model = args.model.split(":", 1)[1]
        from dotenv import dotenv_values
        key = (dotenv_values(REPO / ".env").get("OPENAI_API_KEY")
               or (open(REPO / "openai_key").read().strip() if (REPO / "openai_key").exists() else None))
        from openai import OpenAI
        cli = OpenAI(api_key=key)
        def enc(xs):
            out = []
            for i in range(0, len(xs), 256):
                b = [t.replace("\n", " ")[:8000] for t in xs[i:i + 256]]
                for a in range(5):
                    try:
                        out += [d.embedding for d in cli.embeddings.create(model=model, input=b).data]; break
                    except Exception:
                        if a == 4: raise
                        import time; time.sleep(2 ** a)
            arr = np.asarray(out, np.float32); arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            return arr
    else:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(args.model)
        enc = lambda xs: st.encode(xs, batch_size=128, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    # flat: whole-doc embedding (truncated by the model)
    print("Encoding docs (flat)…", flush=True)
    Dflat = enc(ctext)
    # hier: chunk each doc; keep chunk embs + a doc embedding (mean of chunks)
    print("Encoding docs (chunked, hier)…", flush=True)
    all_chunks, owner = [], []
    for i, t in enumerate(ctext):
        for ch in chunk(t, args.chunk_size):
            all_chunks.append(ch); owner.append(i)
    C = enc(all_chunks)
    owner = np.array(owner, dtype=np.int32)
    Dctx = np.zeros_like(Dflat)
    cnt = np.zeros(len(ctext), dtype=np.float32)
    for j in range(len(C)):
        Dctx[owner[j]] += C[j]; cnt[owner[j]] += 1
    Dctx /= np.maximum(cnt[:, None], 1.0)
    dn = np.linalg.norm(Dctx, axis=1, keepdims=True); dn[dn == 0] = 1.0; Dctx /= dn

    Q = enc(qtext)
    # precompute chunk lists per doc for max-pool
    chunks_of: dict[int, list[int]] = {}
    for j, o in enumerate(owner):
        chunks_of.setdefault(int(o), []).append(j)

    flat_scores_all = Q @ Dflat.T                       # (Nq, Ndoc)
    flat_ndcg, hier_ndcg = [], []
    for qi in range(len(qid)):
        r = rel.get(qid[qi])
        if not r:
            continue
        qv = Q[qi]
        # flat ranking
        order = np.argsort(-flat_scores_all[qi])
        flat_ndcg.append(ndcg_at_k([cid[int(i)] for i in order], r, args.k))
        # hier ranking: doc_score = max_chunk(chunk·q) + α·(docctx·q)
        cq = C @ qv
        maxchunk = np.full(len(ctext), -1e9, dtype=np.float32)
        for d, js in chunks_of.items():
            maxchunk[d] = cq[js].max()
        hscore = maxchunk + args.alpha * (Dctx @ qv)
        order_h = np.argsort(-hscore)
        hier_ndcg.append(ndcg_at_k([cid[int(i)] for i in order_h], r, args.k))

    print("\n" + "=" * 64)
    print(f"MLEB {args.dataset.split('/')[-1]} — model={args.model}, α={args.alpha}, chunk={args.chunk_size}")
    print("=" * 64)
    print(f"  n queries scored: {len(flat_ndcg)}")
    print(f"  NDCG@{args.k}  flat (whole-doc)   = {100*np.mean(flat_ndcg):.2f}")
    print(f"  NDCG@{args.k}  hier (chunk+boost) = {100*np.mean(hier_ndcg):.2f}")
    print(f"  Δ (hier − flat)               = {100*(np.mean(hier_ndcg)-np.mean(flat_ndcg)):+.2f}")
    print("\nMLEB leaderboard placement (overall NDCG@10): Voyage 3 Large 85.7 · Kanon 2 86.0 "
          "(regulatory sub-track Kanon 2 ≈ 91.5). Ours uses a small multilingual MiniLM — "
          "report the flat→hier delta (architecture) + absolute placement (context).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
