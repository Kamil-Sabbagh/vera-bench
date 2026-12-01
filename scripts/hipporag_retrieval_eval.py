#!/usr/bin/env python3
"""Run OUR dense retriever on the HippoRAG multi-hop retrieval harness.

Scope (honest): this evaluates our *base dense retrieval* (the embedding model
+ optional hierarchical doc-context boost) on the de-facto graph-RAG retrieval
benchmarks (HotpotQA / 2WikiMultiHopQA / MuSiQue), using HippoRAG's own
Recall@k definition (|top-k ∩ gold| / |gold|, gold = supporting-fact titles).

What this is NOT: it does not build the entity graph / PersonalizedPageRank
that makes HippoRAG itself win — that is a separate, heavier integration. On
these corpora each "document" is a single paragraph (no internal hierarchy), so
our doc-context boost is near-degenerate here; the value of this run is
*placement* of our dense retrieval vs the published dense baselines
(BM25 / Contriever / GTR / ColBERTv2; v2: NV-Embed-v2 / HippoRAG2).

Data: external_benchmarks/HippoRAG/reproduce/dataset/{ds}.json + {ds}_corpus.json
(shipped in the repo; 1,000 questions per dataset).

Usage:
  .venv/bin/python3 scripts/hipporag_retrieval_eval.py --dataset hotpotqa --n 200
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
HIPPO = REPO / "external_benchmarks" / "HippoRAG" / "reproduce" / "dataset"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# Published baselines (Recall@2 / Recall@5) for placement (from the papers).
PUBLISHED = {
    "hotpotqa":        {"BM25": (55.4, 72.2), "Contriever": (57.2, 75.5), "GTR": (59.4, 73.3),
                        "ColBERTv2": (64.7, 79.3), "NV-Embed-v2 (v2)": (None, 94.5), "HippoRAG2 (v2)": (None, 96.3)},
    "2wikimultihopqa": {"BM25": (51.8, 61.9), "Contriever": (46.6, 57.5), "GTR": (60.2, 67.9),
                        "ColBERTv2": (59.2, 68.2), "NV-Embed-v2 (v2)": (None, 76.5), "HippoRAG2 (v2)": (None, 90.4)},
    "musique":         {"BM25": (32.3, 41.2), "Contriever": (34.8, 46.6), "GTR": (37.4, 49.1),
                        "ColBERTv2": (37.9, 49.2), "NV-Embed-v2 (v2)": (None, 69.7), "HippoRAG2 (v2)": (None, 74.7)},
}


def gold_titles(q: dict) -> set[str]:
    return {sf[0] for sf in q.get("supporting_facts", [])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa",
                    choices=["hotpotqa", "2wikimultihopqa", "musique"])
    ap.add_argument("--n", type=int, default=200, help="number of questions (sample)")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--alpha", type=float, default=0.15, help="doc-context boost weight")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 5])
    args = ap.parse_args()

    qs = json.loads((HIPPO / f"{args.dataset}.json").read_text())[: args.n]
    corpus = json.loads((HIPPO / f"{args.dataset}_corpus.json").read_text())
    passages = [c["text"] for c in corpus]
    titles = [c["title"] for c in corpus]
    print(f"{args.dataset}: {len(qs)} questions over {len(corpus)} passages", flush=True)

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(args.model)
    enc = lambda xs: st.encode(xs, batch_size=128, convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    print("Encoding corpus…", flush=True)
    P = enc(passages)                                   # (N, d) passage embeddings
    # doc grouping by title (title = "document", its passages = "chunks")
    tit2ix: dict[str, int] = {}
    doc_ix = np.array([tit2ix.setdefault(t, len(tit2ix)) for t in titles], dtype=np.int32)
    n_docs = len(tit2ix)
    D = np.zeros((n_docs, P.shape[1]), dtype=np.float32)
    cnt = np.zeros(n_docs, dtype=np.float32)
    for i in range(len(P)):
        D[doc_ix[i]] += P[i]; cnt[doc_ix[i]] += 1
    D /= np.maximum(cnt[:, None], 1.0)
    dn = np.linalg.norm(D, axis=1, keepdims=True); dn[dn == 0] = 1.0; D /= dn

    print("Encoding queries…", flush=True)
    Q = enc([q["question"] for q in qs])

    maxk = max(args.ks)
    res = {v: {k: [] for k in args.ks} for v in ("flat", "hier")}
    for qi, q in enumerate(qs):
        gold = gold_titles(q)
        if not gold:
            continue
        qv = Q[qi]
        flat = P @ qv
        hier = flat + args.alpha * (D @ qv)[doc_ix]
        for variant, score in (("flat", flat), ("hier", hier)):
            order = np.argsort(-score)[:maxk]
            for k in args.ks:
                topk_titles = {titles[int(i)] for i in order[:k]}
                rec = len(gold & topk_titles) / len(gold)
                res[variant][k].append(rec)

    print("\n" + "=" * 64)
    print(f"HippoRAG harness — {args.dataset} ({len(res['flat'][args.ks[0]])} q) — model={args.model}, α={args.alpha}")
    print("=" * 64)
    print(f"{'variant':>8} | " + " ".join(f"Recall@{k:>2}" for k in args.ks))
    print("-" * 64)
    for v in ("flat", "hier"):
        row = "  ".join(f"{100*np.mean(res[v][k]):8.1f}" for k in args.ks)
        print(f"{v:>8} | {row}")
    print("\nPublished baselines on this dataset (Recall@2 / Recall@5):")
    for name, (r2, r5) in PUBLISHED[args.dataset].items():
        print(f"  {name:<20} R@2={r2 if r2 is not None else '  —':>5}  R@5={r5:>5}")
    print("\nNote: our run = plain MiniLM dense retrieval (no entity graph / PPR; "
          "no doc hierarchy on single-paragraph corpora). This is *placement*, not our full system.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
