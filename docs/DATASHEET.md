# Datasheet — VERA-Bench (SAT-TemporalLegalQA, 36-game release)

Following *Datasheets for Datasets* (Gebru et al., CACM 2021). This documents the
**v4 benchmark**: a contamination-free question-answering benchmark over versioned
rules. Version 4.0.0. Released artifact: `games_bench/data/v4_benchmark.jsonl`
(+ `v4_benchmark.croissant.json` metadata). Code license: MIT. **Data license: CC BY 4.0** (see LICENSE-DATA; anchor slice additionally under OGL v3.0 attribution).

---

## 1. Motivation

- **Why was the dataset created?** To measure whether retrieval/QA systems answer with the
  rule **in force at the asked time**, following amendments, cross-references, and
  repeal/re-enactment — the core difficulty of *temporal-legal* corpora (statutes amended
  over time). No existing benchmark is simultaneously version-sensitive, contamination-free,
  and deterministically gradable.
- **Who created it?** The SAT-Graph-RAG project (K. Sabbagh and contributors).
- **What gap does it fill?** Prior temporal-QA sets draw on real knowledge bases (so models
  can answer from pretraining) and prior legal sets rely on expensive expert annotation.
  This benchmark is **invented** (so it cannot be answered from memory) yet **deterministically
  graded** (so no human or LLM judge sets the answer).

## 2. Composition

- **What does an instance represent?** One *question* about one invented game's rules, paired
  with a deterministically-derived gold answer and difficulty tags. (See `v4_benchmark.jsonl`.)
- **How many instances?** Two parts: (a) the **controlled-replicate set** — 338 questions across
  32 hand-authored games sharing one skeleton (~11 question structures; intended for paired system
  comparison; **all 338** deterministically scorable under scorer v2, whose per-item `accept_any`
  spec ships in each row); (b) the **heterogeneous generated set** — 290 questions (family A, incl. hop-free/eventive/stop-early/relative-date variants) + 60 (family B) across 36
  seed-generated, build-time-verified games with varied structure (`v4h_gen`, seed 7). Categories
  (controlled set):

  | category | n | tests |
  |---|---|---|
  | point_in_time (`as_of_multi`) | 64 | rule in force at a date (clause amended ≥3×) |
  | change (`change_multi`) | 64 | what a named amendment changed |
  | cross_ref | 64 | a clause referencing another (explicit section number) |
  | temporal_cross_ref | 64 | reference → a multi-amended clause, as-of a past date |
  | temporal_multi_hop | 18 | a 2-hop reference chain, terminal multi-amended, as-of past |
  | reenact_current / reenact_history | 32 / 32 | repeal-and-re-enact lineage |

  Two further **structurally-novel** categories ship as generators over the same corpus:
  **analytic/aggregate** (answers present in no single clause — most amendments / editions /
  rules-in-force-on-a-date / cross-corpus totals) and **implicit-reference** (defined-term
  references with no section number).

- **Is it a sample or the whole population?** The whole population — every game and question is
  released; there is no held-back split inside this artifact. (A separate held-out corpus is
  used only for internal leakage gating and is not part of this release.)
- **What data does each instance contain?** Stable `id`, `content_hash`, `canary`, `game`,
  `category`, `query`, `target_clause`/`pointer_clause`, version selector
  (`as_of_year`/`amendment_no`), `gold_edition_year`, `gold_text`, and difficulty tags
  (`n_amendments_to_target`, `reference_hops`).
- **Is there a label, and how was it obtained?** Yes — `gold_text`. It is **recomputed from an
  event-sourced operation log** (every clause add/amend/repeal/re-enact, with effective dates)
  by a pure function at export time. It is **never hand-typed and never LLM-judged**. Each row
  also carries `accept_any`: the deterministic **key-fact containment** spec derived from that
  item's own gold (number in word+digit form anchored to its noun, or a span unique across
  clauses *and versions of the same clause*). The scorer is audited on constructed cases
  (FN 0/338; sibling-FP 5/6730 = 0.07%; digit forms 208/208).
- **Are there errors / redundancies / noise?** Gold is correct by construction relative to the
  log; the only "error" surface is the generative authoring of the rulebook text itself.
  Questions are not near-duplicates (a probe showed near-duplication does not change difficulty;
  multi-hop and multi-amendment do — see results doc).
- **Does it contain confidential / personal / offensive data?** No. All content is invented
  board-game rules; no PII, no real persons, no sensitive content.
- **Recommended splits.** Evaluation-only; no training split. Difficulty can be sliced by
  `n_amendments_to_target` and `reference_hops`.

## 3. Collection process

- **How was the data acquired?** The rulebooks were **hand-authored with LLM assistance**
  (Claude) under a fixed structural skeleton; each game was then compiled into an event-sourced
  op-log. Questions are authored as *specs* (category + target clause + version selector); the
  gold text is **derived** from the log, not written.
- **Who/what collected it and over what timeframe?** The project team, 2026.
- **Sampling strategy.** Games were authored to span distinct vocabularies and to include the
  validated hardening levers (multi-amendment version chains; cross-reference/multi-hop;
  repeal-and-re-enact). The analytic category deliberately varies #amendments/#editions/#clauses
  across games so aggregate questions have a single checkable answer.
- **Ethical review / consent.** Not applicable — no human subjects, no scraped personal data.

## 4. Preprocessing / cleaning / labeling

- **What preprocessing was done?** None on instances beyond compiling each game to its op-log and
  deriving gold. The released JSONL is the canonical form.
- **Is raw data saved?** Yes — the full corpus, op-log, and generators are in the repository, so
  every gold answer is regenerable.
- **Software used.** Python; the corpus engine (`games_bench/core.py`) and per-category
  generators. The export is deterministic.

## 5. Uses

- **What is it intended for?** Evaluating version-aware retrieval and QA: point-in-time rule
  resolution, amendment-change identification, (multi-hop) reference following, repeal/re-enact,
  analytic/aggregate computation, and implicit-reference resolution.
- **What should it NOT be used for?** (a) **Training** — it is an evaluation set; training on it
  destroys its contamination-free property (the canary string makes such training detectable).
  (b) A claim about **real statutory** performance without the planned real-data anchor — the
  corpus is synthetic; treat it as a controlled diagnostic, not a naturalistic legal corpus.
- **Has it been used already?** As the internal benchmark for the SAT-Graph-RAG reference systems
  and an external-LLM leaderboard (see `docs/V4_BENCHMARK_RESULTS.md`).

## 6. Distribution

- **How is it distributed?** As a JSONL file plus Croissant metadata, from the project repository;
  intended for mirroring to a persistent host (Hugging Face / Dataverse) with a DOI at release.
- **License / terms.** Code: MIT. Dataset: **CC BY 4.0** (LICENSE-DATA). The real-statute anchor slice contains public sector information licensed under the Open Government Licence v3.0 (attribution included).
- **IP / restrictions.** All content is original/invented; no third-party data.

## 7. Maintenance

- **Who maintains it?** The SAT-Graph-RAG project; contact via the repository
  (<https://github.com/Kamil-Sabbagh/Structure-Aware-Temporal-Graph-RAG-SAT-Graph-RAG->).
- **How can errata / extensions be submitted?** Via repository issues and pull requests
  (the feedback channel). The generated sets are produced by a **seeded parameterized
  generator** (`v4h_gen`, two schema families): new, unseen, build-time-verified games are
  minted from a new seed. **Refresh protocol:** releases are versioned by (generator version,
  seed); results are reported per corpus version and never blended across seeds; a fresh seed
  is published if contamination of a released seed is detected (the canary string makes that
  detectable). Across-seed dispersion of headline contrasts is reported (5 seeds), so seed
  rotation preserves comparability. (The released 36-game set — 24 family A, 12 family B — is generated deterministically and fixed.)
- **Versioning.** Semantic version in the Croissant metadata (`4.0.0`); the canary string and the
  JSONL `sha256` pin each release. Gold is regenerable, so any version is exactly reproducible.

---

## Limitations & ethical / impact statement (summary)

- **Synthetic corpus + real anchor.** The 36-game core is synthetic, but a real external-validity
  anchor is included: a slice of the **Computer Misuse Act 1990** (ss. 1/2/3/3ZA, editions
  1991→2007→2015→2023) from official point-in-time legislation (Open Government Licence). The
  deterministic engine reproduces the official as-held text 13/13 at boundaries and 14/14 at
  intermediate dates. Gold is authoritative official text; a human need only *verify* a sample.
  Broadening the real slice is future work. Artifacts: `data/anchor_cma1990.json`,
  `data/anchor_questions.jsonl`, `data/anchor_verification.md`.
- **Structural homogeneity.** The 36 games span two structurally distinct families (anti-pseudo-replication); the analytic and implicit-reference
  categories are **controlled probes / minimal pairs**, to be read as capability probes, not
  naturalistic content.
- **No human validation / IAA yet.** Gold is deterministic (correct by construction relative to the
  log) but a human-agreement study on a sample is pending; deterministic ≠ human-judged.
- **No SOTA / method claim.** Where a fair non-graph baseline matches the structured system we say
  so; the dataset and the honest reference-baseline map are the contribution.
- **Societal impact.** Low risk: invented game rules, no PII, no dual-use concern. The intended
  positive impact is more rigorous evaluation of temporal/legal QA systems before deployment on
  real regulatory text.
