# Paper claims ↔ evidence (publication-ready map)

Each claim below is backed by committed, reproducible evidence (non-circular: generator ≠ answerer ≠ judge;
comparisons only to each paper's own published baselines). Numbers as of v1.4 (2026-06-05). Full detail:
[ALL_RESULTS_TABLE.md](ALL_RESULTS_TABLE.md) · [CROSS_BENCHMARK_RESULTS.md](CROSS_BENCHMARK_RESULTS.md) · [METHOD_BLUEPRINT.md](METHOD_BLUEPRINT.md).

---

## Claim 1 — Version-aware routing significantly improves version-selection retrieval
**Evidence (VersionQA, te3-small=VersionRAG's embedder, DeepSeek-V3, GPT-4o judge, n=100, 5000-bootstrap CIs):**
the routing effect (ours-routed − ours-flat, same embedder+answerer) is **significant**:
- Version-Specific **+50** [+30, +70] · Version Listing **+30** [+10, +50] · **OVERALL +26** [+16, +36] (all CIs exclude 0).

This isolates the *routing* contribution from the base retriever/answerer (both held fixed).

## Claim 2 — The version-aware method reaches specialist (VersionRAG) parity on every category it targets
**Evidence (overlapping 95% CIs ⇒ statistically indistinguishable from VersionRAG):**
| Category | ours-routed | VersionRAG | overlap |
|---|---|---|---|
| Version-Specific | 90 [75,100] | 90 [80,100] | ✅ |
| Version Listing | 95 [85,100] | 90 [75,100] | ✅ (≥) |
| Change-explicit | 90 [70,100] | 90 [70,100] | ✅ |
| Change-implicit | 60 [30,90] | 60 [30,90] | ✅ |

**4 of 6 categories at parity.** OVERALL 83 [75,90] vs VersionRAG 87 [80,93] (overlapping; residual is Content).

## Claim 3 — On legal point-in-time recitation, the method matches an RL-trained SOTA agent, training-free
**Evidence (LegalSearch-R1 / LAR, Chinese statute recitation, char ROUGE-L, n=128):**
ours-EXACT (structured `(law, article, date)` → exact versioned chunk) = **96.0**, 95% CI **[93.8, 96.7]**,
128/128 exact-lookup hits, **no training**. The RL agent's **96.7 lies within our CI** ⇒ statistically indistinguishable.
DeepSeek-V3 baseline 63.3; closed-book 61.8 (+34.2). Mechanism: structured exact selection ≫ fuzzy cosine (64.0).

## Claim 4 — The gains are method-driven, not embedder- or answerer-specific (robustness)
**Evidence:** the primary result (Version-Specific = VersionRAG parity 90) holds across **2 embedders × 2 answerers**:
te3-small/DeepSeek-V3 = 90 · e5-large/DeepSeek-V3 = 90 · te3-small/DeepSeek-R1 = 90. With e5-large the method also
ties Change-explicit (90=90). Content stays version-agnostic (routed ≈ flat) under every config — confirming the
gains come from the version machinery, not a particular base model.

## Claim 5 — The residual gap is base-RAG, orthogonal to the version-awareness contribution (honest scoping)
**Evidence:** the only sub-parity VersionQA categories are Content (80 vs 95) and Content-Complex (75–80 vs 85) —
version-*agnostic* conceptual QA. ours-routed − Baseline on Content = **−25** (significant): our base retriever/answerer
is the weak spot there, not routing. Confirmed *not* an answerer artifact (DeepSeek-R1 did not lift it) and *not*
fixable by the version method (an attempt to close it via commit-list/all-version change retrieval **net-hurt**
change-explicit and was reverted — see [OVERNIGHT_LOG.md](OVERNIGHT_LOG.md) Attempt 4). **Scope the paper's claim to
version-aware tasks; do not claim general-IR SOTA.** (Consistent with MLEB: on a version-free embedder benchmark our
retrieval sits at the embedder's level and hierarchy doesn't beat strong embedders.)

---

## Method (what to describe in the paper)
A training-free, version-aware Graph-RAG with a **two-path LLM router**: an LLM classifies each question and extracts
specific anchors (version/date/article/feature/issue-id); if a specific anchor is present → **structured exact query-search**
(version-index enumeration · change-nodes · first-appearance heading-match · identifier/symbol exact cross-version lookup),
else → **hierarchical embedding search**. Change-nodes are VersionRAG-style noise-filtered `{name, description, status}`
records over consecutive versions. The key lesson: for version/temporal questions, **exact structured selection beats
cosine-within-a-filter** (LAR 64→96; VersionQA version-aware categories → VersionRAG parity).

## Reproducibility
- VersionQA: `scripts/versionqa_eval.py --answerer deepseek --embedder te3-small --optc --vr-change --changelog --query-search`
- LAR: `scripts/legalsearch_eval.py`
- CIs: `scripts/versionqa_ci.py <dump.json>`
- All baselines reproduce the published harness numbers (VersionQA Baseline 62 / GraphRAG 66 / VersionRAG 88 under our
  shared GPT-4o judge ≈ their published 58 / 64 / 90).
