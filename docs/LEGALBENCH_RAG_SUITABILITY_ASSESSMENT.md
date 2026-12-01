# LegalBench-RAG Suitability for SAT-Graph-RAG

**LegalBench-RAG**: [LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain](https://arxiv.org/abs/2408.10343) (Pipitone & Houir Alami, 2024)

---

## Summary

**Verdict: Partially suitable — complementary to TLR-Bench, but different corpus and no temporal dimension.**

- **Same domain**: Legal retrieval. **Same concern**: Retrieval quality (precise, minimal relevant text).
- **Different corpus**: LegalBench-RAG uses US contracts/privacy policies (ContractNLI, CUAD, MAUD, PrivacyQA). SAT-Graph-RAG uses Brazilian Federal Constitution. You cannot run LegalBench-RAG out-of-the-box on your current Neo4j graph.
- **Different focus**: LegalBench-RAG evaluates **retrieval precision** (snippet-level relevance). TLR-Bench evaluates **temporal correctness** (right version at right date, amendment attribution). Use both for a fuller picture: TLR-Bench for temporal reasoning, LegalBench-RAG for retrieval precision (if you add their corpus or adopt their methodology).

---

## What LegalBench-RAG Is

- **First benchmark for the retrieval step of RAG** in the legal domain.
- **Goal**: Evaluate whether the retriever returns **minimal, highly relevant text segments** (snippets), not document IDs or large imprecise chunks — to reduce context length, latency, and hallucination, and to enable citations.
- **Data**: 6,858 query–answer pairs over a corpus of 79M+ characters, **human-annotated by legal experts**. Built by retracing the context used in **LegalBench** queries to their original locations in the legal corpus.
- **Corpus sources**: ContractNLI, CUAD, MAUD, PrivacyQA (contracts and privacy policies).
- **Evaluation**: Deterministic precision/recall, including at **character level** (snippet overlap).
- **Lightweight**: LegalBench-RAG-mini for fast iteration.

---

## Comparison to SAT-Graph-RAG / TLR-Bench

| Aspect | SAT-Graph-RAG / TLR-Bench | LegalBench-RAG |
|--------|---------------------------|----------------|
| **Domain** | Legal | Legal |
| **Corpus** | Brazilian Federal Constitution + amendments | US contracts, privacy policies (ContractNLI, CUAD, MAUD, PrivacyQA) |
| **Primary focus** | Temporal retrieval (point-in-time, amendments, lineage) | Retrieval precision (minimal relevant snippets) |
| **Task** | “What did Article X say on date D?” / “Which amendments changed X?” | “Retrieve minimal text that supports answering this legal question” |
| **Ground truth** | Correct CTV/version, date ranges, amendment IDs | Snippets = (file path, character start, character end) |
| **Metrics** | Temporal precision, Amendment F1, causal completeness, TLR-Score | Precision, recall (e.g. character-level overlap) |

---

## Suitability for Your Baseline Goals

**Goal**: “I need a baseline to study how good my work is getting, compared to different versions and a baseline.”

- **TLR-Bench** (your current benchmark) is the right **primary** baseline for SAT-Graph-RAG: it measures temporal correctness and amendment tracking on your constitution corpus. Keep using it for version-vs-version and system-vs-baseline comparisons.
- **LegalBench-RAG** is **complementary**:
  - It does **not** measure temporal reasoning (no point-in-time, no amendments). So it does **not** replace TLR-Bench.
  - It **does** measure retrieval quality (precision of retrieved text) on a standard, human-annotated legal benchmark. If you want to report “how good is my retriever at finding the right snippets?” on a public benchmark, LegalBench-RAG is suitable for that **second axis** of evaluation.

**Ways to use LegalBench-RAG:**

1. **Adopt methodology only**: Use LegalBench-RAG’s idea (minimal relevant snippets, character-level or span-level precision/recall) to define similar metrics on TLR-Bench or on your own query–snippet pairs over the Brazilian Constitution (e.g. “retrieved text must contain this span”).
2. **Add their corpus**: Ingest LegalBench-RAG’s corpus (from their download) into a retriever (flat RAG or your pipeline) and run their benchmark script. You then report retrieval precision on LegalBench-RAG alongside temporal metrics on TLR-Bench. This requires ingestion and evaluation integration; corpus is different from your constitution.
3. **Use LegalBench-RAG-mini**: Same as (2) but with the mini split for quick experiments.

---

## How to Download and Run LegalBench-RAG

- **Paper**: [arXiv:2408.10343](https://arxiv.org/abs/2408.10343)
- **Code & data**:
  - **GitHub**: [https://github.com/zeroentropy-ai/legalbenchrag](https://github.com/zeroentropy-ai/legalbenchrag)
  - **Data (corpus + benchmarks)**: [Dropbox (link in repo README)](https://www.dropbox.com/scl/fo/r7xfa5i3hdsbxex1w6amw/AID389Olvtm-ZLTKAPrw6k4?rlkey=5n8zrbk4c08lbit3iiexofmwg&st=0hu354cq&dl=0)

**Setup (from their README):**

```bash
# Clone
git clone https://github.com/zeroentropy-ai/legalbenchrag.git
cd legalbenchrag

# Virtual env
python3.12 -m venv .venv
source .venv/bin/activate

# Dependencies
pip install pip-tools
pip-sync && pip install -e .

# Download data (from Dropbox link above) into ./data/
# Expect: ./data/corpus (raw text files), ./data/benchmarks (JSON benchmark files)

# Run benchmark (your retriever must be plugged in)
python ./legalbenchrag/benchmark.py
```

**Benchmark format**: Each benchmark JSON has test cases; each case has a `query` and a ground-truth array of **snippets**. Each snippet references a file path in the corpus and a character index range. Your retriever returns snippets (or spans); the benchmark script compares them to ground truth (precision/recall, including character-level).

**Regenerating data**: They also provide code to regenerate the benchmark from ContractNLI, CUAD, MAUD, PrivacyQA (requires agreeing to those datasets’ policies and running their generation script).

---

## Recommendation

- **Primary baseline for “how good is my work?”**: Keep **TLR-Bench** and your existing baselines (flat RAG, temporal-naive RAG, SAT-Graph-RAG). Use them for comparing different versions of SAT-Graph-RAG and for temporal/amendment metrics.
- **Optional second axis**: Add **LegalBench-RAG** (or its methodology) if you want to report retrieval precision on a standard legal IR benchmark. Use their corpus + benchmark script, or reuse their evaluation idea on your own corpus and query–snippet pairs.

---

## References

- Paper: [LegalBench-RAG (arXiv:2408.10343)](https://arxiv.org/abs/2408.10343)
- Repo: [github.com/zeroentropy-ai/legalbenchrag](https://github.com/zeroentropy-ai/legalbenchrag)
- Data: Dropbox link in repo README
- Your benchmark: `docs/BENCHMARK_SPECIFICATION.md`, `data/benchmark/tlr_bench_v1.json`
