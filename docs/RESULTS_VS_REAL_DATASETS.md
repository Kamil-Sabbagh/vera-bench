# Results vs. real (external) datasets — one comparison table

> Scope: **real, published datasets only.** Our self-built **Games** benchmark is synthetic and is tracked
> separately (`docs/GAMES_BENCHMARK_COMPARISON.md`) — it has no "paper baseline" to compare against.
> Columns: **dataset / question type / benchmark(s) from the paper(s) / our result / insight.**
> All numbers from committed evaluations (`docs/ALL_RESULTS_TABLE.md`). Honest / post-review framing.

| Dataset | Question type | Benchmark(s) from the paper(s) | Our result | Insight |
|---|---|---|---|---|
| **VersionQA** (software docs · acc %, GPT-4o judge, n=100, te3-small + DeepSeek-V3) | Content (20) | VersionRAG **95** · GraphRAG 80 · base 95 | 80 | version-**agnostic** base-RAG; our **only** significant gap (−25). Not the version contribution. |
| VersionQA | Content-Complex (20) | VersionRAG **85** · GraphRAG 85 | 75–80 | base-RAG; ±5 run/judge noise → inconclusive vs VersionRAG. |
| VersionQA | Version-Specific (20) | VersionRAG **90** · GraphRAG 55 · base 55 | **90** | version-aware path **= VersionRAG (Δ0)**; +50 over flat (sig). |
| VersionQA | Version Listing (20) | VersionRAG **94.7** · GraphRAG 84 · base 42 | **95** | **≥ VersionRAG**; +30 over flat (sig). |
| VersionQA | Change-explicit (10) | VersionRAG **90** · GraphRAG 40 · base 60 | **90** | **= VersionRAG** (n=10 → underpowered, CI overlap). |
| VersionQA | Change-implicit (10) | VersionRAG **60** · GraphRAG 10 · base 20 | **60** | **= VersionRAG** (CI overlap). |
| VersionQA | **OVERALL (100)** | VersionRAG **88** · GraphRAG 66 · base 62 | **84.0 ± 0.8** (3 runs) | **No significant difference on version-aware categories** (TOST, n underpowered); the residual to 88 is **Content base-RAG**, not version-awareness. |
| **LegalSearch-R1 / LAR** (Chinese law · char ROUGE-L, n=128) | Recite article as-of-date | RL agent (SOTA) **96.7** · DeepSeek-V3 63.3 | **96.0** (exact path) | parse + exact-lookup + near-verbatim recitation, **training-free**. 5000-bootstrap CI **[93.8, 96.7]** contains the RL agent's 96.7 → **statistically indistinguishable**. **Scoped:** all 128 queries are canonically phrased (parse 100%); non-canonical robustness untested (would fall back to cosine ~58). |
| **MLEB** (legal embedding leaderboard · NDCG@10 · **version-FREE**) | Legal passage retrieval (no versions) | Kanon 2 **86.0** · Voyage-3-large 85.7 · te3-large 78.9 | ~**79** | **Negative / scoping result:** on version-free general IR we sit **at the embedder's level, NOT SOTA**; our hierarchy is **inert** with a strong embedder. Confirms our edge is version-awareness, not general retrieval. |
| **LegalBench-RAG** (contracts · recall@64 · **version-FREE**) | Clause retrieval (PrivacyQA, ContractNLI, MAUD, CUAD) | Paper baseline **0.622** (same embedder, te3-large) | flat 0.673 / **hier 0.715** | **≥ the paper's baselines on the same embedder.** But on a reduced-distractor mini-config (inflates absolute recall) and **no temporal dimension** → **motivation only, no SOTA claim**. |
| **Python stdlib 3.8–3.12** (independent versioned corpus · acc %) | availability (137) | — *(no published baseline; we built the QA)* | flat 96 / routed 95 | versions self-annotate ("New in version …") → **routing neutral** (a boundary condition; closed-book alone = 62). |
| Python stdlib | added (81) | — | flat 84 / routed 98 | ⚠ routing scoped to the gold version → **leakage artifact**, not a fair win. |
| Python stdlib | deprecated (60) | — | flat 82 / routed 95 | ⚠ same leakage artifact. |
| Python stdlib | changed (43) | — | flat 86 / routed 65 | routing **hurts** (consistent with the VersionQA "change" finding). |

## One-line readout
- **VersionQA** — at **VersionRAG parity on every version-aware category** (Version-Specific 90=90, Listing 95≥94.7, Change-explicit 90=90, Change-implicit 60=60); the residual to 88 OVERALL is version-agnostic Content (80 vs 95). "Parity" is honestly downgraded to **no significant difference (underpowered)**.
- **LAR** — strongest cross-domain result: structured exact-selection **96.0 ≈ RL-agent 96.7**, training-free; CI contains their number. Scoped to canonically-phrased queries.
- **MLEB** — honest **negative**: version-free IR is at embedder level, not SOTA; hierarchy inert.
- **LegalBench-RAG** — sane base retriever (≥ paper baselines), but off-target (no versions, mini-config) → motivation only.
- **Python** — boundary conditions: routing is neutral when versions self-annotate, and the "added/deprecated" wins are leakage artifacts (reported honestly, not claimed).
