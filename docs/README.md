# Documentation

Current documentation for the **Russian СП (Свод правил)** version of TAPIR /
SAT-Graph-RAG — the active system. See the top-level [`../README.md`](../README.md)
for setup and how to run the app + benchmarks.

| Doc | What it covers |
|-----|----------------|
| [BENCHMARK_QUESTIONS.md](BENCHMARK_QUESTIONS.md) | The synthetic СП version-aware benchmark — full bilingual question list, ground truth, provenance, and per-system results (auto-generated). |
| [LEGALBENCH_RAG_SPIKE.md](LEGALBENCH_RAG_SPIKE.md) | External retrieval-validity test on LegalBench-RAG: method, per-embedder results (MiniLM / e5 / text-embedding-3-large), and the flat-vs-hierarchical ablation. |
| [LEGALBENCH_RAG_SUITABILITY_ASSESSMENT.md](LEGALBENCH_RAG_SUITABILITY_ASSESSMENT.md) | Why LegalBench-RAG is the right external benchmark for the retrieval claim. |

The earlier **Brazilian Constitution** version (peer reviews, TLR-Bench specs,
the workshop paper draft, presentations, and the original build guides) is
preserved under [`../legacy/`](../legacy/README.md).
