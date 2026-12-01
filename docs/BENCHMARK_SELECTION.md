# Benchmark Selection — TAPIR / SAT-Graph-RAG

**The story in one line:** we started on *LegalBench-RAG* and were competitive — but it's dated and has no notion of *time/versions*, so we moved to current benchmarks that actually test our core idea.

---

## 1 · Starting point — LegalBench-RAG (2024)

- Legal **retrieval** benchmark (find the right clause/span).
- ✅ **We were competitive** with the benchmark's published baselines.
- ⚠️ **But:** 2024-era, likely *saturated*, English contracts only, and **no temporal/version dimension** — which is the whole point of our method.

## 2 · What we actually need to show

| Track | Question |
|---|---|
| **Retrieval quality** | Do we find the right text? *(on a current benchmark)* |
| **Version / time validity** | Do we return the edition valid *at a given time*? *(our contribution)* |

## 3 · The benchmarks we adopted

| Benchmark | Year | What it adds |
|---|---|---|
| **MLEB** | 2025 | Current legal-retrieval **leaderboard** — replaces LegalBench-RAG for retrieval quality |
| **VersionQA** *(VersionRAG)* | 2025 | QA over **documents that change across versions** — tests picking the *right version* |
| **LegalSearch-R1 / LAR** | 2026 | "Recite the law **as in effect on date D**" — closest to our **amendment** use-case |
| HippoRAG harness | 2024–25 | Standard **graph-RAG** retrieval benchmark — positions us vs other graph systems |
| Legal RAG Bench | 2026 | End-to-end legal RAG *(for later)* |

---

## Takeaway

> **LegalBench-RAG → competitive but dated.**
> We replaced it with a **current retrieval** benchmark (MLEB) and two **version/time** benchmarks (VersionQA, LegalSearch-R1) that test what makes our method different — and early results are promising.
