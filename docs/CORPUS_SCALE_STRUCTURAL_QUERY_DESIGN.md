# Design spec — Corpus-scale temporal-structural query benchmark

**Status:** DESIGN (not built). To be adversarially re-judged before implementation.
**Date:** 2026-06-30.
**Why this exists:** every prior "structure beats baselines" claim in this repo was retracted because the
questions had a single target clause that flat similarity retrieval could reach (and the full-dump LLM
could read). This design targets the one question class where *both* of those baselines fail for a real,
non-strawman reason.

## 1. The gap (with evidence already in hand)

A question whose answer is a **global reduction over the corpus** (aggregate / superlative / count /
structural predicate) has **no retrievable passage**: the answer is computed over many records, not stated
in any clause. Measured on the existing 36-game corpus (437 clauses):

- Query *"which rule has been amended the most times?"* → the gold (most-amended) clause ranks **253 / 437**
  by similarity (219–315 across three phrasings); never in top-k. Flat-RAG is **structurally** unable to
  surface it — amendment-count is metadata, not content. (`scripts/` probe, deterministic.)
- A structured groupby over the event log returns it **exactly** (§2.2.1 of *dewfell*, amended 5×).
- Full corpus ≈ **16k tokens at 36 games** → fits a 32k window today (so the LLM is *not* locked out at this
  size). The lockout is a property of **corpus scale**; the flat-RAG failure is **scale-independent**.

**Defensible thesis:** *For temporal/structural aggregate queries over versioned law, naive flat-RAG provably
fails (no retrievable passage) and the full-dump LLM is feasibility/cost-bounded by corpus size, so a
structured temporal index is required. Building that index from prose is the open problem.*

## 2. New question categories (deterministic gold from the event log)

All gold is a deterministic reduction over the event-sourced corpus — no LLM, reproducible — exactly like
`derive_gold`. Each carries an optional `as_of` year for version-time semantics.

| category | example | gold = reduction | answer type |
|---|---|---|---|
| **AGG-superlative** | "Across all rulebooks, which clause has been amended the most times [as of 2014]?" | argmax amendment-count per clause (≤ as_of) | clause id |
| **AGG-count** | "How many rules were amended at least 3 times before 2020?" | count over per-clause amendment-counts | integer |
| **STRUCT-predicate** (content × structure) | "Which ruleset currently scores its core item at eight points **and** amended that rule at least four times?" | filter: value==8 ∧ amend_count≥4 | game id(s) |
| **TRAVERSAL-aggregate** (graph-specific) | "Which penalty is referenced by the most distinct offences, as of 2014?" | path(offence→penalty) + count distinct sources + time filter | clause id |

The first three are answerable by any structured index (relational or graph). **TRAVERSAL-aggregate is the
one where a graph beats flat SQL** (path + count-distinct + as-of in one traversal); it is the only place we
claim "graph" rather than "structured index."

## 3. Scoring

The answer is an **identity or an integer**, not prose, so scoring is **exact-match** after normalization
(clause id / game id set equality; integer equality). No paraphrase tolerance needed (and no containment
gaming surface). Value-bearing predicates reuse the audited `value`-accept. Deterministic, no judge LLM.

## 4. Baselines (the honest comparison — no strawman)

| system | how it answers | expected result |
|---|---|---|
| **flat-RAG + LLM reader** | top-k by similarity → reader | **fails** (no passage to retrieve) — shown |
| **agentic / map-reduce LLM** | scan corpus in chunks, accumulate counts, reduce | *can* succeed; **cost = O(corpus) per query** — the load-bearing baseline |
| **text-to-SQL / relational index** | compile question → SQL over a temporal schema | succeeds on AGG/STRUCT; **peer structured baseline** (kills "graphs are special") |
| **graph index** | typed-edge traversal + aggregation | O(query); **beats flat SQL only on TRAVERSAL-aggregate** |
| **full-dump LLM** | whole corpus in context → answer | ceiling **until corpus exceeds the window**, then infeasible |

## 5. Scale axis (the load-bearing experiment)

Generate corpora at **G ∈ {36, 200, 1000, 5000}** games. Plot, per query category:
1. full-dump feasibility: corpus tokens vs {8k, 32k, 128k, 1M} windows (when does it stop fitting).
2. **agentic-LLM accuracy AND token-cost** vs G (does accuracy hold? does cost blow up?).
3. structured-index cost (≈ flat in G) and accuracy (exact).
4. flat-RAG accuracy (≈ 0 throughout — the scale-independent floor).

The claim is **carried by the cost/accuracy curves**, not a single table: index cost flat, agentic-LLM cost
rising, flat-RAG accuracy ~0, full-dump infeasible past the window.

## 6. Claims we make — and explicitly do NOT make

**Make:** (i) flat-RAG is insufficient for aggregate/superlative/structural-predicate queries
(scale-independent); (ii) full-dump LLM is feasibility/cost-bounded by corpus size; (iii) a structured
temporal index answers in O(query); a **graph** specifically beats flat SQL on TRAVERSAL-aggregate;
(iv) **extracting the temporal/amendment/cross-ref structure from prose is the open problem** (the existing
held-out 0/43 extraction result is the evidence) — that is what makes this hard for real law.

**Do NOT claim:** "graph beats a relational DB on simple aggregates" (false — only traversal);
"the LLM is impossible" (it is cost/feasibility-bounded, not impossible — the agentic baseline can succeed);
"structure extraction is solved."

## 7. Novelty positioning

A **temporal-legal versioned text-to-structured-query benchmark** + an **extraction challenge**. Differs from
static KGQA / Spider-style text-to-SQL by the **version-time + amendment-event + cross-reference** axes
(as-of-date aggregates, "before amendment N", reference-count superlatives). Related work to compare/cite:
text-to-SQL, temporal KGQA, TimeQA / StreamingQA (temporal), GraphRAG/HippoRAG (graph retrieval), and the
repo's own VersionQA/LAR anchors.

## 8. Pre-registered falsifiers (what would sink this)

- If the **agentic map-reduce LLM matches the index at acceptable cost even at large G**, the claim weakens
  from "structure required" to "structure is cheaper" — report it honestly as such.
- If a **cheap non-structural trick** (e.g., the LLM builds a one-time metadata sidecar, then queries it)
  closes the gap, the structured index is not necessary — report it.
- If **STRUCT-predicate questions are solvable by flat-RAG** because the content half dominates retrieval,
  that category is invalid — drop it.
- If the **TRAVERSAL-aggregate gap over text-to-SQL is small**, withdraw the graph-specific claim and keep
  only "structured index required."

## 9. Build order (only if the design clears re-judging)

1. Add the 4 categories to the generator with deterministic gold (reuse the event log + `refs`).
2. Deterministic demo: flat-RAG-recall vs structured-index-exact across G (no API) — confirms §1 at scale.
3. text-to-SQL / relational baseline (deterministic compile) — the peer structured system.
4. Agentic map-reduce LLM baseline + full-dump ceiling — **needs the Qwen reader (tunnel)**; measure
   accuracy + token-cost vs G.
5. Re-judge the **results**.
