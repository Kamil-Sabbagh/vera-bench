# Difficulty, Full-Dump Saturation, and Retrieval under Version-History Depth

This note records an honest investigation into *where* the benchmark is hard for a frontier
LLM, prompted by the observation that gpt-4o long-context solves the controlled set at ~99%
when handed the whole change-log. Two findings, one negative and one positive. Both are
reproducible from committed scripts; numbers are from gpt-4o (`all-MiniLM-L6-v2` retriever).

## Finding 1 (negative): full-dump frontier LLMs solve versioned QA at every lever

When the **entire version history is in the prompt** (the "full-dump" setting), gpt-4o is not
separated from a structured version-aware resolver by any difficulty lever we scaled. A new
themed hard-tier generator (`games_bench/v4_hardtier.py`, shipped through the real reference
systems via `games_bench/v4_hardtier_eval.py`) scales reference **hops H** and **amendments A**
together:

| tier | H | A | date-blind | FAIR+ (1-hop) | iter | induced | oracle | **gpt-4o (full dump)** |
|---|---|---|---|---|---|---|---|---|
| T0 | 2 | 4 | 0% | 0% | 100% | 100% | 100% | **91%** |
| T1 | 3 | 6 | 0% | 0% | 100% | 100% | 100% | **100%** |
| T2 | 4 | 8 | 0% | 0% | 100% | 100% | 100% | **100%** |
| T3 | 5 | 10 | 0% | 0% | 100% | 100% | 100% | **100%** |
| T4 | 6 | 12 | 0% | 0% | 100% | 100% | 100% | **100%** |

A separate **composition** probe (`scripts/composition_probe.py`) asks for an arithmetic
combination of K independently-amended, version-resolved values (award = Σ valueᵢ as of Y):
gpt-4o is **100%** across sum-of-2 (A=2…8) and sum-of-3 (A=4, 8), while a structured store
computes it exactly. So version depth, chain depth, **and** compositional arithmetic over
resolved values are all solved in-context.

**Reading.** The 99% full-dump number is not a flaw to engineer away — it is the *no-retrieval
upper bound*. Frontier models, handed the whole history, read and reason over it competently.
(Honest scope note: the audited value-accept is paraphrase-tolerant only for number-words ≤16,
so we cannot stress *large-integer* arithmetic; for realistic rule values the result is robust.
We do **not** manufacture difficulty via hard-to-track value encodings or shuffled layouts —
that would game the metric, not measure a capability.)

The structured systems behave exactly as designed at every tier (retrieval lands on the entry
clause 24/24; iter/induced/oracle hold 100%; FAIR+ 1-hop and date-blind fail), which is asserted
by a regression test (see Tests).

## Finding 2 (positive): in the retrieval setting, structure's value grows with depth

The benchmark's structure argument is about **retrieval**: when the model must *fetch* the right
version from a corpus rather than receive the whole history, a version-blind retriever cannot
distinguish the A+1 near-identical versions of a clause, so the **in-force** version is often
absent from the top-k — and the answer becomes unrecoverable. `scripts/retrieval_probe.py`
scales amendment depth A on one value clause and feeds the SAME gpt-4o reader from three
retrieval policies (top-k=5):

| A (amendments) | naive RAG (version-blind) | version-aware (structure) | date-blind | naive recall@5 |
|---|---|---|---|---|
| 2 | 93% | 93% | 0% | 100% |
| 4 | 75% | 81% | 0% | 93% |
| 8 | 50% | 75% | 0% | 62% |
| 14 | **25%** | **93%** | **0%** | **25%** |

**Reading.** Version-blind RAG **degrades monotonically with version-history depth** (93→25%),
tracking its retrieval recall (the in-force chunk falls out of the top-k as versions multiply).
**Version-aware / structured retrieval holds** (75–93%, flat — the 75–93% band is reader-vs-
distractor noise at n=16, not a retrieval miss; version-aware recall is 100%). **Date-blind
fails every as-of query** (0%) — version-awareness is required. At depth-14 the structure-vs-
naive gap is **93% vs 25%**, and it widens with depth. This is consistent with, and adds a
*scaling axis* to, the existing leaderboard finding (naive RAG ≈14% on the heterogeneous set).

## Why the two findings differ

Full-dump removes the retrieval bottleneck — the model sees every version with its date, so
resolution is easy. Retrieval reintroduces the bottleneck: the difficulty is *finding* the
in-force version among many, which is exactly what version-aware structure solves and a
similarity-only retriever cannot. The benchmark's contribution is therefore the **retrieval
map**, not full-dump difficulty.

## Two scoring artifacts caught during this work (and fixed)

1. **Span-locked accept.** A digit-valued terminal clause made `derive_accept` emit a rigid span
   (`"is worth 59"`), scoring gpt-4o paraphrases as wrong (a false 0%). Fixed by using
   number-words, which trigger the paraphrase-tolerant value-accept. (Lesson re-confirmed: a
   T0=0% that contradicts a known-easy baseline is a metric smell, not a result.)
2. **Bare-number rejection.** The audited value-accept deliberately rejects bare numbers
   ("15" without "points"). In the terse retrieval setting gpt-4o often answers "15", so correct
   answers were scored wrong. The standalone retrieval probe therefore uses a **number-match
   scorer** (right value present, no wrong value; format-agnostic) — appropriate for an isolated
   probe, not a change to the benchmark's official scorer.

## Reproduce

```
python -m games_bench.v4_hardtier_eval            # Finding 1: full-dump hard-tier table
python -m games_bench.v4_hardtier_eval --no-llm   #   structured-only (no API)
python scripts/composition_probe.py 12            # Finding 1: compositional lever
python scripts/retrieval_probe.py 16              # Finding 2: retrieval under depth
```

Artifacts: `games_bench/data/v4_hardtier_eval.json`, `v4_composition_probe.json`,
`v4_retrieval_depth.json`.

## Tests

`tests/test_hardtier.py` asserts (no API): hard-tier gold verifies at every tier; the
structured systems hold (iter/induced/oracle ≥ 95%) while FAIR+ 1-hop and date-blind fail;
and the retrieval mechanism degrades for naive while version-aware holds.
