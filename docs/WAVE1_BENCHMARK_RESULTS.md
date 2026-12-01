# Wave-1 External-Benchmark Results (smoke-tests)

**Goal:** verify SAT-Graph-RAG's *retrieval* runs on current, SOTA-tracked external
benchmarks and produces comparable numbers — **free/local, no paid LLM judge**.
**Framing (chosen):** *architecture delta* (flat vs our hierarchical chunk+doc-context
boost, **identical embedder**) + *absolute placement* on the current leaderboards.
Embedder throughout: `paraphrase-multilingual-MiniLM-L12-v2` (the small model our СП
system uses). Adapters: `scripts/legalbench_rag_spike.py`, `scripts/hipporag_retrieval_eval.py`,
`scripts/mleb_retrieval_eval.py`. External data under `external_benchmarks/` + HF cache.

## Results

| Benchmark | Track | Metric | our **flat** | our **hier** | Δ | origin baseline | current SOTA (named) |
|---|---|---|---|---|---|---|---|
| LegalBench-RAG (48 q smoke) | legal span retrieval | Recall@64 | 0.507 | **0.557** | **+10%** | RCTS + text-embedding-3-large (2024) | 2025: SAC / RCTS-SBERT (arXiv 2510.06999) |
| HippoRAG · HotpotQA (200 q) | multi-hop retrieval | Recall@5 | 53.2 | 53.2 | 0 (degenerate) | BM25 72.2 / ColBERTv2 79.3 | NV-Embed-v2 94.5 / **HippoRAG2 96.3** |
| MLEB · australian-tax-guidance (112 q) | regulatory retrieval | NDCG@10 | 51.5 | 52.1 | +0.6 | — | Voyage 3 Large 85.7 / Kanon 2 86.0 (overall); Kanon 2 reg ≈ 91.5 |
| MLEB · uk-legislative-long-titles (78 q) | regulatory retrieval | NDCG@10 | 80.2 | **86.2** | **+6.0** | — | (same — note: SOTA is 10-dataset *overall* avg) |
| MLEB · irish-legislative-summaries (500 q) | regulatory retrieval | NDCG@10 | 54.0 | **67.1** | **+13.0** | — | (same) |

## What the numbers say (honest) — CORRECTED after α=0 ablation

> **CORRECTION (adversarial review):** the "flat vs hier" gain below is **mostly chunking fixing
> MiniLM's ~512-char truncation, NOT our doc-context boost.** α=0 ablation on irish (500 q):
> flat (whole-doc, truncated) **54.0** → chunk-max-pool **α=0** **65.2** → chunk + our boost **α=0.15** **67.1**.
> i.e. of the +13.0, **+11.1 is chunking** and only **+1.9 is our hierarchical α-boost**. The original
> framing over-attributed the gain to our architecture. The honest claim is small (~+2 NDCG@10 from the
> doc-context boost); the chunking lift is a generic long-doc trick, not our contribution.

- The flat→hier numbers (tax +0.6, UK +6.0, irish +13.0) conflate two effects; the **α=0 control above
  separates them** and must be reported. Re-run α=0 on all datasets before citing any number.
- On UK-legislative the chunked retriever reaches **86.2** (≈ MLEB overall SOTA *average*) — but this is
  placement context with a small-n (78 q) caveat and is *not* a per-dataset SOTA comparison.
- **Multi-hop Wikipedia (HippoRAG) is NOT our strength** and we should not lean on it. Single-paragraph
  corpora have no doc→chunk hierarchy (so flat==hier), and this smoke-test uses plain dense MiniLM with
  **no entity graph / PersonalizedPageRank** — so we land below even BM25 (53.2 vs 72.2 R@5). The
  graph/PPR component (the part that makes HippoRAG win) is a separate, heavier integration.
- **LegalBench-RAG** behaves as the 2024 spike showed (hier > flat); kept only as a familiar sanity
  anchor, reported against 2025 SOTA (SAC/RCTS-SBERT), not its own 2024 baseline.

## Caveats

- **Samples:** LegalBench 48 q and HippoRAG 200 q are *smoke* samples; MLEB tax/UK are full (112/78),
  irish full (500). Small-n → wide CIs (esp. UK 78 q). Full runs + bootstrap CIs needed before any claim.
- **MiniLM is small/multilingual** — absolute numbers sit below proprietary SOTA except where the
  hierarchy closes the gap (UK). The honest claim is the *delta at fixed embedder*, not "we beat SOTA".
- **MLEB SOTA (85.7/86.0) is the 10-dataset overall average**, not the per-dataset number for
  tax/UK/irish — so "UK 86.2 ≈ SOTA" is placement context, not a strict per-dataset win. Need their
  per-dataset breakdown for an exact comparison.
- All metrics are **retrieval-side** (Recall@k, NDCG@k) — **no paid LLM judge used**, per the
  "make it work first" directive.

## VersionQA (the pivot — real version-aware benchmark, judge-free first signal)

After the adversarial review (docs/ADVERSARIAL_REVIEW_AND_PLAN.md), the strategy pivoted: **stop using the
home-grown synthetic Russian benchmark as the scientific claim; prove the method on real external
version/temporal benchmarks with published baselines.** Primary target: VersionQA / VersionRAG
(arXiv 2510.08109; 34 versioned docs, 100 Q; published Baseline 58 / GraphRAG 64 / VersionRAG 90 overall).

Published bar reproduced from their result CSVs (DeepSeek-R1-70B judge):

| category | n | Baseline | GraphRAG | VersionRAG |
|---|---|---|---|---|
| Content Retrieval | 20 | 95 | 85 | 100 |
| Content Retrieval Complex | 20 | 80 | 80 | 80 |
| Version-Specific Content Retrieval | 20 | 55 | 45 | 100 |
| Version Listing & Inquiry | 20 | 35 | 80 | 100 |
| Change Retrieval (implicit) | 10 | 0 | 10 | 60 |
| Change Retrieval (explicit) | 10 | 50 | 50 | 80 |
| OVERALL | 100 | 58 | 64 | 90 |

**Judge-free version-targeting result** (`scripts/versionqa_version_targeting.py`, .md corpora = Node assert/errors + Bootstrap, 28 versioned docs, 4,226 chunks; n=17 version-naming Q):

| metric | flat (version-blind) | our version routing |
|---|---|---|
| version-hit@1 | **23.5%** | 100% |
| version-hit@5 | 70.6% | 100% |

**Honest reading:** the informative number is **flat = 23.5%@1** — version-blind cosine retrieves the wrong
edition 76% of the time because versions are near-duplicates; deterministic version routing fixes it (the
"aware=100%" is true *by construction* for named-version questions, so it is a sanity check, not a result).
This reproduces the *mechanism* behind VersionRAG's 55→100 on Version-Specific, on real external data with
**no self-judge / no leakage / no survivorship filter** — the clean foundation the review demanded.

**Limits / not-yet-claims:** (1) only 17/100 Q mapped (conservative topic+version detector — expand);
(2) version routing alone = what VersionRAG already does, so this does not yet *differentiate* us — the
differentiation must come where even VersionRAG is weak (Change Retrieval *implicit* = 60, and the **hard
case where the version is NOT named**); (3) no end-to-end QA accuracy vs 58/64/90 yet (needs their
DeepSeek-R1-70B judge, deferred). Spark PDFs not yet ingested.

## Next

1. **Full-size runs + CIs:** LegalBench mini (194/dataset), HippoRAG full 1,000 per dataset, remaining
   MLEB datasets (gdpr-holdings, echr, contractual-clause, license-tldr, scalr, consumer-contracts-qa).
2. **(optional)** Re-run the architecture on a stronger open embedder (e5-large-v2 / BGE-M3) to chase
   competitive *absolute* numbers — only if we decide to compete on placement as well as delta.
3. **Wave 2 (needs the judge):** VersionQA/VersionRAG (the version-aware bullseye) and Legal RAG Bench
   2026 (end-to-end, retrieval-vs-reasoning decomposition). Deferred until paid judge is enabled.
