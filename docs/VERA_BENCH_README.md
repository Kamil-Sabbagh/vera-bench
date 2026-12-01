# VERA-Bench — a contamination-free *diagnostic* benchmark for temporal versioned-rule QA

> A fully-controllable generator of **versioned, amended rule corpora** with **deterministic,
> event-sourced gold answers**, plus a **fair-baseline protocol** for honestly measuring whether
> structured/graph retrieval actually helps. Companion artifact to the paper
> [`docs/PAPER_DRAFT.md`](PAPER_DRAFT.md).

**One-line finding:** across six settings, once baselines are made *fair* (matched retrieval budget,
document routing, a planning agent, an index for aggregates), a structured/graph index provides **no
capability a competent baseline lacks** — its value is *efficiency, determinism, and verifiable
provenance*, not capability. The benchmark caught our own "structure wins" claims twice.

---

## Why this exists

Two things make "does structure help temporal/legal QA?" hard to measure honestly:

1. **Contamination.** Real statutes are in pretraining data, so apparent competence may be memorization.
   VERA-Bench corpora are *invented* → closed-book accuracy sits at the floor (≈0%); any in-context score
   reflects *reading*, not recall.
2. **Weak baselines.** "Structure is necessary" claims are routinely set against crippled baselines
   (top-1 retrieval, no routing, a one-line agent). VERA-Bench ships a *fair-baseline suite* so the claim
   can be tested properly.

We position VERA-Bench as a **controlled diagnostic instrument** (synthetic by design, with a **real
multi-statute anchor** — 141 questions across 5 UK Acts from official point-in-time legislation, our engine
reproducing the as-held text 83/83 at boundaries and 116/123 at intermediate dates) — *not* a deployable
legal-QA dataset.

## What's in it

- **Event-sourced corpora.** Each "game" is a rulebook built from a base tree + an amendment log; any
  clause's point-in-time text at any version is recoverable. Two structurally distinct families; varied
  chain depth; ≥3 paraphrase templates per question.
- **9 question categories:** `as_of_multi`, `change_multi`, `relative_date`, `cross_ref`,
  `temporal_cross_ref`, `temporal_multi_hop`, `stop_early`, `reenact_current`, `reenact_history`.
- **Deterministic gold** — a pure function of the event log (no LLM in the gold path).
- **Audited scorer** — normalized containment; paraphrase-tolerant (number-words, keyterm bag) but
  **version-discriminative** (a wrong-version answer fails) and **anti-gaming** (length cap).
- **Parametric difficulty** — corpus size, chain depth, amendment count, implicit-reference rate, and
  aggregation scale all dial up on demand (used to show the instrument retains headroom).

Default release: **36 corpora**, ~450 clauses, 161 amendments, **350 questions** (+192 paraphrases).

## The fair-baseline suite

full-context LM · flat retrieval @k · route-then-retrieve · **real** ReAct agent (reasoning +
decomposition) · text-to-SQL / structured index · graph (edges *induced from text*, with curated edges as
a labeled ceiling). Shared encoder + scorer; matched budget; cluster-bootstrap 95% CIs.

## Headline results (see the paper for tables/figures + CIs)

| setting | naive | strongest fair baseline | structured | capability gap |
|---|---|---|---|---|
| retrieval @ k | top-1: 2% | flat@5: 96% (L1) / 64% (L2) | 99% / 66% | none |
| scale | sim@5: 38% | route→retrieve: 89% | 93% | routing artifact |
| corpus aggregate | flat-RAG: ~0% | text-to-SQL / cache-agent: 100% | 100% | none (known index) |
| implicit extraction | cue-linker: 0/20 | gpt-4o & deepseek: 20/20 | — | none |
| cross-document scoping | naive agent: 35% | **competent agent: 98%** | 100% | none (agent-engineering) |
| headroom (exact aggregation, N↑) | — | LLM reader: 100%→**0%** | 100% | reader vs. programmatic |

## Reproduce

```bash
# deterministic (no LLM):
python scripts/sat_fair_rag_eval.py            # retrieval @k (L1 recall)
python scripts/sat_fair_rag_eval.py --pool     # scale / routing
python scripts/sat_crossdoc_probe.py           # cross-document setup
# with an LLM (OpenAI-compatible; gpt-4o / deepseek used here):
python scripts/sat_llm_extraction.py --model gpt-4o      # implicit-reference extraction
python scripts/sat_crossdoc_agentic2.py --seeds 3        # strong agent vs structured
python scripts/sat_headroom.py                           # headroom (exact aggregation at scale)
python scripts/sat_fair_rag_eval.py --reader gpt-4o --na 5 --nb 5 --no-para   # L2 answer accuracy
python -m games_bench.v4_anchor_multi                    # real-law anchor: 141 Q across 5 UK statutes (OGL)
python scripts/make_paper_figures.py            # regenerate all figures from artifacts
```
Artifacts land in `games_bench/data/sat_*.json`; figures in `docs/figures/`.

## License & metadata

Data: **CC-BY-4.0** (`LICENSE-DATA`). Code: **MIT** (`LICENSE`). A datasheet and Croissant metadata
accompany the release. Generator/gold/scorer: `games_bench/v4h_gen.py`, `games_bench/v4_games.py`
(`derive_gold`), `games_bench/v4_score2.py`.

## Citation

See [`docs/references.bib`](references.bib) and the paper draft [`docs/PAPER_DRAFT.md`](PAPER_DRAFT.md).
