# LegalBench-RAG retrieval spike

**Goal:** validate the *retrieval* claim (separate from the temporal claim) on a
standard, external, expert-annotated legal-IR benchmark — and isolate the
contribution of our **hierarchical doc-context boost** vs flat dense retrieval.

**Benchmark:** [LegalBench-RAG](https://github.com/zeroentropy-ai/legalbenchrag)
(Pipitone & Houir Alami, 2024) — 6,889 expert-annotated query→answer pairs over
714 legal documents (CUAD, MAUD, ContractNLI, PrivacyQA). Ground truth = exact
**character spans**; metric = char-level precision/recall over retrieved spans.
We run the **mini** sample (194/dataset, sorted by document → fewest docs), per
their `benchmark.py`, with their exact metric (ported in
`scripts/legalbench_rag_spike.py`).

## What this tests (and what it does NOT)

- **Tests:** our retrieval subsystem — does it recover the relevant text, and
  does our hierarchical structure help? The planner's Cypher/version track never
  fires here (no versions, English text) — only the embedding retrieval is
  exercised. That is the correct scope for the retrieval claim.
- **Does NOT test:** the temporal graph contribution (no versions in these
  contracts). That is the separate, real-Изм / synthetic temporal track.

## Result (mini, 776 queries, 72 docs, 14,504 chunks)

Model = `paraphrase-multilingual-MiniLM-L12-v2` (the model our СП system uses),
fixed 600-char chunks, doc-boost α=0.15. **flat** = chunk cosine only;
**hier** = `chunk_cos + α·doc_cos` — identical model and chunks, so the delta is
purely our hierarchical signal.

| k | flat recall | hier recall | Δ | flat prec | hier prec |
|---|---|---|---|---|---|
| 2 | 0.047 | **0.057** | +21% | 0.028 | 0.031 |
| 4 | 0.075 | **0.087** | +16% | 0.021 | 0.024 |
| 8 | 0.106 | **0.128** | +21% | 0.016 | 0.018 |
| 16 | 0.141 | **0.173** | +23% | 0.011 | 0.013 |

**Finding:** the hierarchical doc-context boost gives a **consistent +16–23%
relative recall lift** (and higher precision) over flat dense at every k — on a
standard external benchmark, with the embedding model held constant. The
mechanism generalises beyond the Russian СП corpus.

## Competitive absolute numbers (strong open embedder)

Swapping our small multilingual MiniLM for an **open** English retriever
(`intfloat/e5-large-v2`, with `query:`/`passage:` prefixes), same RCTS-style
chunking, **no reranker**, through the same pipeline (mini, 776 q):

| k | flat recall | hier recall | flat prec | hier prec |
|---|---|---|---|---|
| 8 | 0.246 | 0.257 | 0.053 | 0.054 |
| 16 | 0.332 | 0.356 | 0.036 | 0.038 |
| 32 | 0.436 | 0.460 | 0.025 | 0.026 |
| 64 | 0.536 | **0.570** | 0.016 | 0.017 |

**Per-dataset recall@64 vs the paper** (proprietary `text-embedding-3-large` +
RCTS, no reranker):

| Dataset | Ours (e5, open) | Paper (3-large) |
|---|---|---|
| PrivacyQA | 0.751 | 0.842 |
| **ContractNLI** | **0.681** | 0.617 |
| MAUD | 0.240 | 0.283 |
| CUAD | 0.608 | 0.747 |
| **average** | **0.570** | **0.622** |

**Finding:** with an **open** embedder and no reranker we reach **recall@64 ≈
0.57**, within ~5 points of the paper's best (0.62) and **beating it on
ContractNLI**. The remaining gap is the embedder (open e5 vs proprietary
3-large), not the pipeline — and the hierarchical boost still adds +4–7% recall
at every k. Reproduce:
`python scripts/legalbench_rag_spike.py --per-bench 194 --model intfloat/e5-large-v2 --chunk-size 500`.

## Same-embedder fair comparison (the paper's exact embedder)

To remove the embedder as a confound, we ran the paper's exact embedder
(`text-embedding-3-large`, via the OpenAI API:
`--model openai:text-embedding-3-large`), same RCTS chunking, **no reranker**
(mini, 776 q):

| k | flat recall | hier recall | flat prec | hier prec |
|---|---|---|---|---|
| 8 | 0.314 | 0.333 | 0.058 | 0.061 |
| 16 | 0.435 | 0.464 | 0.043 | 0.045 |
| 32 | 0.552 | 0.584 | 0.029 | 0.031 |
| 64 | 0.673 | **0.715** | 0.019 | 0.021 |

**Per-dataset recall@64 vs the paper (identical embedder):**

| Dataset | Ours (hier) | Paper |
|---|---|---|
| PrivacyQA | 0.834 | 0.842 |
| ContractNLI | **0.846** | 0.617 |
| MAUD | **0.366** | 0.283 |
| CUAD | **0.816** | 0.747 |
| **average** | **0.715** | 0.622 |

**Findings:** (1) with the embedder fixed, the hierarchical boost adds **+4 pts
recall@64** (and a lift at every k) over flat — a pure pipeline contribution;
(2) our pipeline **matches/exceeds the paper on the same embedder** (our flat
0.673 ≥ their 0.622 avg; we beat them on ContractNLI/MAUD/CUAD, ≈match PrivacyQA).

**Caveat on the absolute parity:** the mini config samples 194 queries/dataset
sorted by document → **fewer distractor documents** (72 total) than the full
6,889-query benchmark, which inflates absolute recall for everyone. So the
cleanest claim is the **hier-vs-flat lift** (identical setup, no sampling
confound) and **at-parity-or-better with the paper using their embedder** — not
"new SOTA." Confirming on the full benchmark is the next step.

## The embedding model is the dominant factor (recall@64)

Same pipeline + RCTS chunking (500 chars), same mini split (776 q) — only the
embedder changes:

| Embedding model | dim | access | flat recall@64 | hier recall@64 | hier lift |
|---|---|---|---|---|---|
| MiniLM-L12 (our СП model) | 384 | open/local | 0.257 | 0.301 | +17% |
| e5-large-v2 | 1024 | open/local | 0.536 | 0.570 | +6% |
| text-embedding-3-large | 3072 | OpenAI API | 0.673 | 0.715 | +6% |
| paper (3-large + RCTS) | 3072 | — | — | 0.622 (avg) | — |

Absolute recall is embedder-bound (0.30 → 0.57 → 0.72), but the hierarchical
boost helps at every tier — and *most* where the embedder is weakest (MiniLM
+17% vs +6%), consistent with the doc-context signal compensating for a weaker
chunk encoder. The pipeline/hierarchy is the constant.

## Honest caveats (do not over-claim)

1. **Absolute numbers are low and NOT competitive with the paper's SOTA.** Two
   causes, both fixable and unrelated to the pipeline: (a) our embedding model is
   a small multilingual MiniLM — the paper's baselines use large English
   embedders (e.g. `text-embedding-3-large`); (b) naive fixed 600-char chunking
   vs their recursive splitter. Precision is especially low because gold spans
   are tiny and coarse chunks carry many off-target chars.
2. The valid, reportable result here is the **relative lift** (hierarchy vs flat,
   same model/chunks), not the absolute recall.

## Next steps to make it paper-grade

- Swap in a strong embedder (and/or better chunking: recursive/semantic
  boundaries, smaller chunks) → competitive **absolute** recall@k for a
  reference table against the paper's baselines.
- Add the section level (3-level boost) where contract structure is detectable.
- Scale from mini → full 6,889 queries for the final numbers.

Reproduce: `.venv/bin/python3 scripts/legalbench_rag_spike.py --per-bench 194`
(data is gitignored under `data/legalbench_rag/`; download from the
LegalBench-RAG Dropbox linked in their README).
