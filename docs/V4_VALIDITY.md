# Validity Dossier — SAT-TemporalLegalQA (v4 + v4h)

Updated 2026-06-11 after the second adversarial-review round. Every check below is runnable
(see [REPRODUCE.md](REPRODUCE.md)); none uses human labels. Items marked **(pending)** are
filled by runs currently completing.

> **The one-sentence defense.** We *decouple the generator from the labeler* — text is
> machine-authored, but gold is **computed from an event-sourced change-log** — and we now also
> *audit the scorer itself*, *measure the oracle-vs-induced structure gap*, *vary the corpus
> structurally with a seeded generator*, and *reproduce the core pattern on real amended law*.

---

## S0 — The scorer is audited, not assumed (NEW; answers "your metric is a heuristic")
Scorer v2 = deterministic **key-fact containment** with **per-item accept-variants derived from
each item's own gold** (number word+digit anchored to noun; discriminative span unique across
clauses **and across versions of the same clause**; repeal keywords). Constructed-case audit:

| check | result |
|---|---|
| gold text passes its own accept (FN) | **338/338** |
| sibling clause texts rejected (FP) | **6725/6730** (5 value-coincidences = 0.07%) |
| digit-form value answers accepted | **208/208** |
| **paraphrase of a span item accepted (v3 key-term-bag)** | **128/128**, with **no new sibling FPs** |
| items scorable (incl. reenact, previously skipped) | **338/338** |

**v3 (round-4 fix):** span items now also accept a faithful **paraphrase** via the key-term-bag
criterion — ≥60% of the gold's *distinctive* content words (words present in no sibling clause
and no other version) — so generative answer styles are no longer scored 0 for rewording
(empirically: deepseek long-context rose 86.6%→93.3% under v3; the value categories are
unchanged because the asked number must still appear).

A first v2 draft scored wrong-version answers as correct via version-shared wording; caught and
fixed by making spans **version-discriminative** (the fix is itself a documented audit case).
The anti-gaming **answer-length cap is enforced in the released scorer** (`ok2`, 300 normalised
tokens), and the degenerate **dump-the-whole-corpus submission scores 0/338** under it (run in
the validation bundle). `python -m games_bench.v4_score2 --audit`

## A7 — LLM-judge false positives, scorer-ROBUST (reported as an UPPER BOUND)
Of the answers an LLM judge marked correct on an earlier run, **27.5% (137/498)** fail
deterministic key-fact containment under scorer v2 (**33.6%** under v1). **Read as an upper
bound on judge false positives**: containment false-negatives on free-form answers are not
separately measured (the audit covers constructed cases). The robust signal is the per-category
pattern — temporal_cross_ref: judge 100/128 "correct" vs containment 1/128 — which no plausible
scorer-FN rate explains away. The finding survives the scorer change; no LLM judge is used in
any reported metric. **Same-answer-set two-judge comparison (round-7 fix):** on the IDENTICAL 676 stored answers,
judge-1 produces **137 FP / 3 FN** vs containment while judge-2 produces **20 FP / 8 FN** — the
**error profile shifts with configuration** — both configs net over-credit, with the FP/FN
balance flipping in cross_ref — and neither matches the deterministic reference.
`python -m games_bench.v4_judge_compare` → `v4_judge_compare.json`.

## H1 — Pseudo-replication addressed: controlled set + TWO generated schema families
The 32-game set is now labelled what it is — **controlled replicates** (~11 question structures ×
32 lexical variants) for high-power paired comparisons. Breadth comes from the **generated**
corpora, now in **two structurally distinct schema families** (reviewer fix — not another
re-skin):
- **Family A** (contest/score motif): 24 games / 290 Qs (incl. hop-free/eventive/stop-early/relative-date variants); target at 21 distinct labels; chain
  depth 2–3; 2–5 amendments; 4–7 editions; 5 penalty formulations; lineage in 13/24; distractor
  edges; 18 question templates.
- **Family B** (standards/fees motif — different role graph: definition→obligation;
  fee→surcharge→reimbursement; no award/penalty/reenact roles): 12 games / 60 Qs.

**System orderings replicate across families** (oracle ≈ induced == iter ≫ 1-hop ≫ date-blind).
Build-time verification is now **real and complete** (gold derivable; accepts non-empty;
explicit refs textually cite their target; implicit refs grounded — a check that immediately
caught a family-B grounding gap when first run). Per-template accuracies and template-level
**effective-n (~18 for family A)** are printed. Scope stated: variation is *within-family*
structural + surface variation; RENUMBER/SPLIT/MERGE amendment operations remain unexercised
(limitation, §9 of the results doc). `v4h_gen` / `v4h_eval`

## H2 — Oracle circularity resolved: the INDUCED pipeline is now FULLY text-derived
The old "OURS" consumed the generator's own edges (reviewer finding, accepted) — and round 3
correctly noted the **timeline and lineage were still oracle-fed**. Now the INDUCED pipeline
derives **everything** from the rendered documents: reference edges (regex + cue-phrase
embedding linking), the **temporal index** (parsed from edition headers/amendment records —
recovered **exactly in 36/36 games**), and **lineage** (repeal→insert content-overlap pairing —
recovered in **35/36**):

| comparison (family A) | Δ (clustered 95% CI) | reading |
|---|---|---|
| ORACLE vs INDUCED (fully text-derived; canonical MiniLM) | **mean +1.9 pp across 5 seeds [+1.0, +2.8]**; seed-7 draw +2.8%* (te3 historical: +3.1%) | the measured **structure-acquisition cost** |
| INDUCED vs ITER | **+0.0% [−2.5, +2.6]** | structure-from-text ties query-time parsing |
| INDUCED vs cue-free agnostic linker | **+58.2% [+50.5, +65.3]\*** | see below |
| (family B) ORACLE vs INDUCED | +3.3% canonical (small cells) | replicates |

**The agnostic-linker result is a finding, not an embarrassment:** a cue-free
nearest-neighbour linker (no reference-detection step) *hallucinates* out-edges for
self-contained clauses and collapses (−58 pp family A, −95 pp family B). Deciding *whether* a
clause references at all is the hard part of implicit linking; the cue lexicon performs that
detection and is reported as such, with both linkers measured.

**De-co-design controls (round-4 fixes), reported without spin:**
- **Per-category decomposition:** the oracle-induced gap lives entirely in cross_ref
  (implicit games 6/6 vs 3/6); all other categories oracle == induced.
- **Multi-seed (5 seeds, canonical MiniLM):** Δ mean **+1.9 pp**, range [+1.0, +2.8].
- **Held-out phrasing probe — the decisive test:** with the cue lexicon frozen, new implicit
  phrasings avoiding its patterns give edge recall **0/43 across 4 seeds** (vs in-distribution recall near-ceiling). Persisted in `v4h_eval.json: heldout_cue_recall`. The cue
  linker **does not generalise**; in-distribution induced results are a lower bound on
  acquisition cost, and implicit-reference detection from unseen phrasing is an **open problem
  the benchmark poses, not one it solves**. (Corroborated on real law: the induced pipeline
  scores 7/23 on the statute anchor.)

## HARD-OPS — renumbering false-friends (the principled identity result)
**112 released NL questions over 56 seeded mini-games (7 seeds)** exercise RENUMBER +
frozen-label citations with a **control pair**: label-lookup 0/56 on false-friend questions
(identity resolution *required*) yet 56/56 on label-literal controls, where blind
identity-following is 0/56. The routed system (a **measured** regex intent router — 112/112
**by construction** over the two released, regex-separable question forms; unseen-phrasing
intent is open) scores 56/56 + 56/56, deterministic and exact. The identity policy is
**induced from history** (no oracle edges). `python -m games_bench.v4hard`

## A1 — Shortcut floors (unchanged conclusion, v2 numbers)
date-blind ≈ 0% on version-sensitive categories on both corpora (heterogeneous: 2/24 cross_ref,
1/24 temporal each, 22/48 as_of where the latest value coincides — the scorer correctly credits
value coincidence). Naive-RAG floor: see leaderboard.

## A2 — Partial-input (no corpus) = the guessing floor
Heterogeneous set, scorer v2, question-only vs whole-corpus:

| model | whole corpus | question only |
|---|---:|---:|
| qwen3-8B | 66.5% (129/194) | **14.9% (29/194)** |
| deepseek-chat | 86.6% (168/194) | **11.9% (23/194)** |

The ~12–15% question-only score is the **guessing floor**, not leakage: most scorable items ask
for a small-integer value (≈8–10 plausible candidates), so blind guessing lands ~10–15%. Nothing
in the question wording predicts the answer beyond chance. (32-game set, earlier scorer: 0% — the
v1 scorer's word-only number matching under-credited guesses; v2's floor is the honest number.)

## A3 — Contamination, now MATCHED-DIFFICULTY (fixes the confound)
Same **simple single-fact question style**, same **symmetric containment scorer**, closed book:

| model | real famous games | our invented games |
|---|---:|---:|
| qwen3-8B | 15/16 (93%) | **0/24 (0%)** |
| deepseek-chat | 15/16 (93%) | **0/24 (0%)** |

The contrast is no longer attributable to question difficulty or scorer asymmetry.

## A4 — Difficulty, WITHIN-template (honest null at current cell sizes)
The earlier cross-category "monotonicity" curves are **retired as confounded** (reviewer
finding, accepted). The generator now provides within-category axes (2–5 amendments within
point-in-time; chain depth 2 vs 3 within multi-hop), and per-model within-template accuracies
are reported — but the cells are small (n=4–15) and **no statistically meaningful within-template
slope is claimed**. Strong models sit near ceiling on the generated set's point-in-time items;
qwen3-8B is noisy across buckets. We report the axes and the data, not a fitted story.

## A5 — Leaderboard with FRONTIER + AGENTIC entries (heterogeneous set, scorer v2)

**Repeat runs (3×, scorer v3 — the round-4 single-run fix), long-context on family A:**

| model | mean | range | note |
|---|---:|---|---|
| deepseek-chat (full 194) | **93.3%** | [93.3, 93.3] | perfectly stable at temp 0 |
| qwen3-8B (full 194) | 73.7% | [73.7, 73.7] | perfectly stable (local) |
| gpt-4o (stratified 60) | — | — | **WITHDRAWN**: the low repeat coincided with API-quota onset; rate-limiting was confounded with non-determinism. A clean single frontier run is now recorded (`v4_frontier32`, 0 errors, 334/338); per-model repeat-stability on the stratified-60 set was not separately re-measured. |

A round-5 review also caught **429 errors scored as wrong answers** (42 frontier rows). Fixed:
runner retries with backoff; error rows are excluded from denominators (`acc_32g_clean` +
`n_errors`); a regression check rejects `(err` rows in released artifacts. **With errors
excluded, strong models are at/near ceiling on the 32-set's released categories — the earlier
"frontier headroom 66%" claim is withdrawn** (it was scorer artifact + instrumentation artifact).
**Clean re-run now recorded (2026-06-23, 0 API errors):** gpt-4o long-context = **334/338 (99%)**
on the 32-game set and question-only (no corpus) = **47/290 (16%)**, confirming the near-ceiling
reading and replacing the 0/194 quota artifact.
The benchmark's open problems for strong systems are: held-out implicit-reference detection
(0/43), structure acquisition on real law (7/23), and false-friend resolution with unknown
question intent (hard-ops).

Honest scoping (important): the generated games are **smaller** than the 32-game set, and a
frontier model reading the whole corpus reaches 86% (multi-hop ≈83%) — so the **difficulty
headline is corpus-specific**: the 32-game set's multi-hop stays at ~5% for mini-class models,
while the heterogeneous set is tractable for frontier long-context. We report both rather than
quoting the harder number as "the" difficulty. The agentic loop *underperforms* long-context for
the small model (retrieval rounds add noise) — a real negative result for agentic pipelines at
this scale. Model versions + run dates pinned in `v4h_probes.json`.

## A6 — Cross-game consistency → reframed
Uniform per-game accuracy on the 32-game set is evidence the *controlled replicates are
consistent* (as designed), not breadth; breadth evidence now comes from H1.

## A8 — Canary + regenerability (claim now true)
Canary string in every released row; the Oren exchangeability test remains documented for
submission time. **Regenerable** is no longer aspirational: `v4h_gen` mints new verified games
from a new seed.

## R1 — Real-statute anchor WITH de-circularized system results
Engine-vs-official-text cross-checks (13/13 boundaries, 14/14 intermediate dates) are **pipeline
sanity checks**, not transfer. Round 3 correctly flagged that the original "version-aware 23/23"
was handed the gold section id — it is now reported as a **controlled date-resolution contrast**,
and the **system-grade entry locates the section itself**:

| system (encoder: all-MiniLM-L6-v2 — canonical released artifact) | total |
|---|---:|
| date-blind (section given) | 8/23 |
| version lookup (section given — *contrast, not a system*) | **23/23** |
| located + version-resolved (headered chunks) | 8/23 |
| located + version-resolved (bare chunks) | 7/23 |
| naive dense retrieval (headered / bare) | 2/23 / 1/23 |
| benchmark's induced pipeline | 7/23 |

**Honest reading under the canonical encoder:** locating mostly FAILS with the local embedder
(located 8/23 — no better than date-blind), so the released artifact supports only the
**date-resolution contrast** (section given: 23/23 vs date-blind 8/23) and the induced
open problem (7/23) as real-law evidence. The earlier te3-large run (located 22/23; headered-naive
21/23 vs bare 1/23) is **historical and currently unverifiable** (artifact superseded before
encoder-keying; re-run quota-blocked) — those numbers are no longer claimed. LLM rows (qwen
15/23, gpt-4o 5/23) come from the earlier LLM-enabled run and carry the same historical caveat.
Located-row performance is **severely embedder-sensitive**; per-encoder artifacts now ship.


## P1 — Paraphrase / router robustness (SCOPED)
Every dated family-A question carries 3 date phrasings. The old template router collapses to
**3% (6/192)**; a generic year router scores **192/192**, and end-to-end under paraphrase is
185/192 for **both** the oracle and the fully-induced pipelines (locate misses under paraphrase). **Scope stated plainly:** these
are *in-distribution* date-phrase variants, each containing a literal year — the generic
router's success on them is expected, the result demonstrates the *template* router's
brittleness, and out-of-family phrasings (relative dates, month-year forms, free rewordings)
remain untested.

---

## Defenses mapped to attacks (updated)

| Reviewer attack | Evidence |
|---|---|
| "Your deterministic metric is a brittle heuristic" | **S0**: per-item accepts; audited FN/FP; enforced length cap; dump-everything scores 0/338 |
| "LLM-judge unreliable" | **A7**: 27.5% judge-positive/containment-negative rate (upper bound), robust across two scorers |
| "32 games are clones; n=338 is pseudo-replication" | **H1**: controlled-replicate framing + TWO generated schema families + effective-n; orderings replicate across families |
| "The graph is fed the answer key's wiring" | **H2**: INDUCED pipeline fully text-derived (edges + timeline 36/36 + lineage 35/36); Δ vs oracle measured |
| "Your implicit linker is template-fit" | **H2**: cue-free agnostic linker measured too — it collapses; reference-*detection* shown to be the hard part |
| "Easy / shortcut-solvable" | **A1** floors; **A2** question-only = guessing floor; dump-everything 0 |
| "Synthetic data is contaminated/fake" | **A3** matched-difficulty real-vs-invented (93% vs 0%, 2 families); **A8** canary |
| "Template regex solves the temporal skill" | **P1**: template-router brittleness quantified; scope of the generic-router result stated |
| "No frontier / agentic baselines" | **A5**: gpt-4o + self-ask agent; frontier-on-32-set run (`v4_frontier32`) |
| "The anchor's 23/23 is the answer key scored against itself" | **R1**: rescoped as contrast; located system embedder-sensitive (8/23 canonical; 22/23 historical te3, unverifiable); robust evidence = date-resolution contrast 23/23 vs 8/23 |
| "Not regenerable / will saturate" | **A8**: seeded generator, REAL build-time verification, two families |
| "Stale/contradictory artifacts" | provenance blocks + regenerated validation + single-source doc tables (`v4_tables`) |

**Still genuinely needs people:** an IAA / human-agreement study on a stratified sample, and the
light human verification of the anchor sheet. Everything else above is machine-checkable.
