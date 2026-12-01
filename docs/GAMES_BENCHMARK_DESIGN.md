# Games Versioned Benchmark — design, pipeline, and first results

A self-built, **version-aware** benchmark with **perfect deterministic ground truth**, built to test
the version-awareness contribution (and a novel **cross-reference-temporal** category) in a leakage-free
domain. Reviewed by a multi-agent round table (developer / researcher / senior-architect / eval-specialist)
and green-lit GO-WITH-CONDITIONS by an A\* reviewer; the 5 conditions are implemented (see below).

> **Scope (honest):** this is a *controlled probe* with perfect gold — NOT the standalone headline. Every
> claim it makes must be replicated on real versioned corpora (VersionQA / LAR / СП editions) for external validity.

---

## 1. Core principle (kills the prior benchmark's circularity)
**An LLM writes only rule prose; CODE owns identity, structure, versions, amendments, and ALL ground truth.**
The single canonical state is an **append-only typed amendment LOG**; `replay(log, v)` reconstructs the corpus at
any version, and every gold answer is computed from the log. No LLM is in the ground-truth or judging loop;
the judge is exact-match / set-F1. (Default prose writer is *procedural* — deterministic, zero-cost, distinctive
per node; an LLM writer is a one-flag upgrade for the final high-fidelity corpus.)

## 2. The 5 pinned decisions (A\* reviewer's blocking conditions, implemented)
1. **Identity = immutable `uid` ≠ displayed `§-label`** (a version-scoped attribute). All gold keys on `uid`, so
   RENUMBER/SPLIT/MERGE cannot corrupt first-appearance / point-in-time / xref gold. `core.py`.
2. **Log is the only canonical state**; snapshots/validity are derived by `replay()`; `content_hash()` freezes it.
3. **Cross-refs are edges with `mode`+`incorporates`; prose carries a `{{XREF}}` slot rendered via the EDGE**, so
   text can never desync from the edge (AMEND_XREF auto-updates the rendered label). Cross-ref-temporal gold is
   COMPUTED by graph traversal, never authored.
4. **Lineage is a DAG** (cycle-creating SPLIT/MERGE rejected); first-appearance computed as both
   `node_first` and `lineage_root_first`.
5. **Freeze + gates** (`freeze.py`): G1 invariants, G2 serialization round-trip hash, G3 every gold recomputes
   from the log. Generation is reproducible (fixed seed).

## 3. Pipeline (modules)
| Module | Phase | Role |
|---|---|---|
| `games_bench/core.py` | — | `Op`, `Corpus.replay()/at(v)`, gold (point-in-time, change, first-appearance, version-index, xref-temporal), invariants, hash |
| `games_bench/generate.py` | P0–P2 | skeleton + procedural prose + sampled amendment ops → `data/corpus.json` |
| `games_bench/questions.py` | P4 | balanced questions across 6 types, anchor-implicit primary, uniqueness-checked → `data/questions.json` |
| `games_bench/freeze.py` | P5 | gates + `data/manifest.json` |
| `games_bench/evaluate.py` | ingest+eval | (uid,version) unit index (te3-small), ours-flat vs ours-routed, deterministic gold-ID metrics + bootstrap CIs |

**Reproduce:**
```
.venv/bin/python3 -m games_bench.generate  --games 8 --versions 6
.venv/bin/python3 -m games_bench.questions
.venv/bin/python3 -m games_bench.freeze
.venv/bin/python3 -m games_bench.evaluate  --embedder te3-small --k 5
```

## 4. Question types & metrics (gold = ID/ID-set, deterministic)
| Type | Metric | Path tested |
|---|---|---|
| point_in_time (implicit=PRIMARY / explicit) | exact (uid,version) acc@1 | embedding within version / exact §-label lookup |
| cross_ref_temporal | target acc@1 | graph: find source → follow xref edge → target@v |
| change_explicit | exact-unit acc@1 | version-scoped retrieval of the edited node |
| change_implicit | set-F1 over changed uids | structured change-set between versions |
| first_appearance | version-id accuracy | version index |
| version_index | exact-list accuracy | version index |

Eval contrasts **ours-flat (version-blind dense)** vs **ours-routed (version-aware + structured paths)** under
identical conditions, isolating version-awareness. Routing *classification* is assumed (perfect router) so numbers
isolate version-aware RETRIEVAL, not intent classification (the classifier is validated separately).

## 5. Final results (8 games × 6 versions, 353 nodes, 1518 units, 232 questions, te3-small, n=232)
corpus hash `7ce0a8d20cea28ac`; all gates PASS. Metric = primary per category (deterministic gold).
| Category | n | ours-flat | ours-routed | Δ routed−flat (95% CI) |
|---|---|---|---|---|
| point_in_time | 80 | 7.5 | **72.5** | +65.0 [53.8, 75.0] ✅ |
| ↳ implicit (content, PRIMARY) | 48 | 8.3 | **54.2** | +45.8 [31.2, 60.4] ✅ |
| ↳ explicit (§-label, structured) | 32 | 6.2 | **100** | +93.8 [84.4, 100] ✅ |
| cross_ref_temporal | 42 | 0.0 | **100** | +100 ✅ |
| change_explicit | 48 | 27.1 | **68.8** | +41.7 [29.1, 56.2] ✅ |
| change_implicit | 32 | 7.7 | **100** | +92.3 [87.5, 96.6] ✅ |
| version_index | 8 | 0.0 | **100** | +100 ✅ |
| first_appearance | 22 | 22.7 | **50.0** | +27.3 [9.1, 45.5] ✅ |
| **OVERALL** | 232 | **11.4** | **79.3** | **+67.9 [62.0, 73.7] ✅** |

**All 6 categories statistically significant** (95% CI excludes 0). Readable artifacts:
`games_bench/data/rulebooks/*.md` (rendered documents per game, all versions),
`games_bench/data/QUESTIONS_READABLE.md` (questions + gold), `data/corpus.json` (the log), `data/questions.json`.

**Reading:** the benchmark is genuinely version-sensitive — **version-blind retrieval fails (8.5)** because
consecutive versions are near-duplicates, while **version-aware routing succeeds (71.5)**. The *honest retrieval*
contests (point-in-time-implicit 6→52, change-explicit 19→46) show the version-scoping effect with realistic,
sub-100 difficulty; the structured categories (cross-ref, change-implicit, version-index, explicit) reach ~100
via the graph/index path that version-blind embedding cannot do. The routing effect is statistically significant
overall and on 5/6 categories (first-appearance n=16 too small).

## 5b. Real-world-shaped corpus files (ingestion realism)
Real versioned corpora ship as **separate per-version editions** and/or a **base document + amendment files**
(cf. the Russian СП standards: base + "Изм №1/2/3"). To make ingestion robust to that — and to make amendments
explicit — the corpus is materialized to disk (`python -m games_bench.materialize`):
```
games_bench/data/corpus_files/<game>/
   base.md                      # the base edition (v0)
   v0.md … v5.md                # one full rulebook SNAPSHOT per version (separate files)
   amendments_v1.md … v5.md     # explicit AMENDMENT/changelog per version (modified/added/repealed/renumbered/split, with before→after)
```
- **Per-version files** mean a real RAG ingests N separate edition files per game (not a clean in-memory tree).
- **Amendment documents** make the 146 amendment ops visible and give change-extraction systems (VersionRAG-style) real amendment text to read.
- **File-ingestion robustness verified** (`python -m games_bench.ingest_files`): parsing the on-disk per-version
  files reproduces the internal replay EXACTLY (1518 units, 0 mismatches) — ingestion does not depend on the in-memory structure.

## 6. Status & next steps (deferred per plan)
Built & verified: generation, gold, gates, ingest, eval, CIs. **What to benchmark against later** (round-table
must-haves before publication): add BM25 / GraphRAG / VersionRAG / closed-book / oracle-retrieval baselines;
LLM-prose corpus + fictional-distance check; human-validation sample with IRR; real-corpus replication; hidden
test split. Scale (more games/versions) for tighter CIs on the small categories.
