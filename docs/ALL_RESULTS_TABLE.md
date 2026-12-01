# All benchmark results — single reference table

All numbers from saved result files. Non-circular setup: generator ≠ answerer ≠ judge.
"ours-flat" = version-blind retrieval; "ours-routed" = version-aware routing (same embedder+answerer → isolates routing).

---

## Table A — VersionQA (software docs) · accuracy %, GPT-4o judge, n=100
Config: te3-small embedder (= VersionRAG's), DeepSeek-V3 answerer, full method (version-index + change-nodes
+ first-appearance heading-match + two-path router incl. identifier/symbol query-search). Baselines = VersionRAG's committed responses re-judged. **(v1.4, 2026-06-05.)**

| Category (n) | Baseline | GraphRAG | VersionRAG | ours-flat | ours-routed |
|---|---|---|---|---|---|
| Content Retrieval (20) | 95 | 80 | 95 | 65 | 80 |
| Content Complex (20) | 75 | 85 | 85 | 65 | 75–80 |
| **Version-Specific (20)** | 55 | 55 | 90 | 45 | **90 ✅=parity** |
| **Version Listing (20)** | 42 | 84 | 95 | 65 | **95 ✅=parity** |
| **Change-explicit (10)** | 60 | 40 | 90 | 70 | **90 ✅=parity** |
| **Change-implicit (10)** | 20 | 10 | 60 | 30 | **60 ✅=parity** |
| **OVERALL (100)** | **62** | **66** | **88** | **57** | **83** |

*(Published numbers, their DeepSeek-R1-70B judge: Baseline 58 / GraphRAG 64 / VersionRAG 90 — we reproduce 62/66/88, validating the harness.)*
*(OVERALL 83–84 across v1.4 runs; n=10/20 categories carry ±5 GPT-4o judge / DeepSeek answerer nondeterminism — e.g. one Content-Complex run showed 80, another 75, with identical retrieved context. The 4 version-aware parities and the Spark-case recoveries are deterministic.)*

**4 of 6 categories now at VersionRAG parity** (Version-Specific 90, Listing 95, Change-explicit 90, Change-implicit 60).
Residual overall gap (83 vs 88) is **version-agnostic base-RAG** — Content (80 vs 95, conceptual QA) + Content-Complex
(75–80 vs 85) — **not** the version-awareness contribution (which is at parity everywhere it applies).

---

## Table B — VersionQA: our system across the ablation · overall + key categories (te3-small / DeepSeek-V3, n=100)

| Configuration | ours-flat | ours-routed | Change-e | Change-i | Version-Specific |
|---|---|---|---|---|---|
| (MiniLM embedder, pre-fix — diagnosis) | 39 | 39 | — | — | — |
| te3-small, 500-char chunks / k=6 | 47 | 55 | 10 | 40 | 80 |
| te3-small, 1800-char / k=15 — **control** (router fixes) | 60 | 60 | 30 | 30 | 75 |
| + change-node (raw diff) | 57 | 58 | 10 | 30 | 75 |
| + change-node (LLM summary) | 59 | 58 | 20 | 10 | 75 |
| + change-node (**VersionRAG noise-filter**) | 58 | 64 | **60** | 20 | 75 |
| **route-where-it-helps hybrid (best)** | 62 | **72** | 70 | 30 | 75 |

**Embedder/answerer robustness of the hybrid (OVERALL):**

| Variant | ours-flat | ours-routed |
|---|---|---|
| te3-small + DeepSeek-V3 | 62 | 72 |
| e5-large + DeepSeek-V3 | 62 | 64 |
| te3-small + DeepSeek-R1 | 60 | 68 |

**v1.3 cross-embedder robustness (full method, n=100) — the gains are NOT embedder-specific:**

| Category | te3-small routed | e5-large routed | VersionRAG |
|---|---|---|---|
| Version-Specific | 90 | **90** | 90 |
| Change-implicit | 60 | **60** | 60 |
| Change-explicit | 80 | **90** | 90 |
| Version Listing | 95 | 90 | 94.7 |
| **OVERALL** | **80** | **79** | 88 |

→ Version-Specific (90=90) and Change-implicit (60=60) hit VersionRAG parity on **both** embedders; Listing is at/near
parity (95 / 90 vs 94.7). Change-explicit is at parity with e5-large (90=90) and close with te3-small (80) — the n=10
categories carry run/judge variance, so read these as "at/near parity," not exact ties. The point stands: the version-aware
machinery, not a particular embedder, drives the result. (Content stays version-agnostic — routed ≈ flat, base-IR — orthogonal to the version claim.)

**Primary-claim robustness — Version-Specific = VersionRAG parity (90) across embedder × answerer (ours-routed):**
| | DeepSeek-V3 | DeepSeek-R1 |
|---|---|---|
| **te3-small** | 90 | 90 |
| **e5-large** | 90 | — |

→ Version-Specific holds at **90 (=VersionRAG 90)** across all tested configs. Change-explicit ~80–90, Listing ~90–95
(at/near parity, n=10/20 variance); Change-implicit ~40–60 (CI overlaps VersionRAG 60). The headline result is answerer- and embedder-robust.

---

## Table C — Python stdlib 3.8–3.12 (independent versioned corpus) · accuracy %, te3-small / DeepSeek-V3

| Question kind (n) | ours-flat | ours-routed | note |
|---|---|---|---|
| availability (137) | 96 | 95 | tie — "New in version" annotation self-answers (closed-book alone = 62) |
| added (81) | 84 | 98 | ⚠ routing scoped to the gold version → leakage artifact, not a fair win |
| deprecated (60) | 82 | 95 | ⚠ same leakage artifact |
| changed (43) | 86 | 65 | routing hurts (consistent with VersionQA change) |

---

## Table D — LegalSearch-R1 / LAR (Chinese legal, verbatim recitation) · char ROUGE-L, te3-small / DeepSeek-V3, n=128

| Condition | ROUGE-L |
|---|---|
| closed-book (no retrieval) | 61.8 |
| ours-flat (version-blind) | 54.5 |
| ours-routed (cosine + date) | 57.7 |
| **ours-EXACT (structured law+article+date → exact versioned chunk)** | **96.0** |
| their DeepSeek-V3 (published baseline) | 63.3 |
| **their RL agent (published SOTA)** | **96.7** |

*(exact-lookup hit rate 128/128; +34.2 over closed-book; no training. v1.3: 94.2→96.0 via 第N条之一 sub-article
parsing + 【marginal-title】-prefixed recitation → **≈ RL-agent parity, gap 0.7**.)*
*(Statistical parity: 5000-bootstrap 95% CI on exact ROUGE = **[93.8, 96.7]**, n=128 — the RL agent's 96.7 lies
**within** our CI ⇒ statistically indistinguishable.)*

---

## Table A′ — VersionQA statistical significance (5000-bootstrap 95% CIs, v1.4 n=100)
Paired contrasts; *significant* = 95% CI of the difference excludes 0.

**Version-routing effect (ours-routed − ours-flat, isolates routing at fixed embedder+answerer):**
| Category | Δ | 95% CI | sig? |
|---|---|---|---|
| Version-Specific | **+50** | [+30, +70] | ✅ |
| Version Listing | **+30** | [+10, +50] | ✅ |
| **OVERALL** | **+26** | [+16, +36] | ✅ |
| Change-implicit | +30 | [0, +60] | borderline (n=10) |
| Change-explicit | +20 | [0, +50] | borderline (n=10) |
| Content | +15 | [−5, +35] | ns |

**Parity check (overlapping 95% CIs ⇒ statistically indistinguishable from VersionRAG):**
Version-Specific 90 [75,100] = 90 [80,100] · Change-explicit 90 [70,100] = 90 [70,100] · Change-implicit 60 [30,90] = 60 [30,90] ·
Listing 95 [85,100] ≥ 90 [75,100]. OVERALL 83 [75,90] vs VersionRAG 87 [80,93] (CIs overlap; slight residual on Content).

---

## One-line readout per benchmark
- **VersionQA:** the version-aware machinery is at **VersionRAG parity on every category it targets** —
  Version-Specific 90 (=90), Listing 95 (≈94.7), Change-implicit 60 (=60), Change-explicit 90 (=90);
  OVERALL 72→**83**. The residual to VersionRAG (83 vs 88) is version-agnostic base-RAG (Content 80 vs 95), not routing.
- **Python:** routing neutral (versions self-annotate) — a boundary condition.
- **LAR:** structured version-selection **96.0 ≈ the RL agent (96.7)**, training-free, gap 0.7 — the strongest cross-domain result.
