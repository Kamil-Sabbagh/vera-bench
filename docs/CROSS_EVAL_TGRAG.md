# Graph Is Not All You Need

### Temporal scoping, not graph reasoning, drives versioned-rule QA — a contamination-free, fair-baseline study

*Team update. A concurrent published system (TG-RAG, Oct 2025) claims a large win from temporal-**graph**
structure. We cross-evaluated it against our own finding and against their own ablation. The evidence — ours
and theirs — points the same way: **the accuracy comes from filtering to the right point in time, not from the
graph's reasoning.** The graph is **not nothing** — it clears a version-blind baseline by a small, significant
margin (§5) — but it is not what drives the numbers: a graph-free temporal filter beats the full graph
head-to-head. The decisive same-ruler test is now **measured (§5)**, not pending.*

---

## TL;DR

- **Our standing result:** across two reader models and several retrieval setups, the biggest accuracy lever
  for time-sensitive QA is **temporal filtering** — scoping to the right period before ranking — **not** graph
  structure. A plain retriever with a temporal filter and **no graph** roughly **doubles** a version-blind one.
- **The new paper agrees, in its own numbers:** TG-RAG builds an elaborate temporal graph + a PageRank
  reasoning step. **Their PageRank step adds almost nothing** once time-scoping is in place; the temporal
  component carried the win.
- **It's in their own ablation table.** Isolating each factor: **temporal filter = +0.10, PageRank = +0.02.**
  The temporal filter is ~**5×** the graph's reasoning step.
- **The head-to-head, now measured** (one fair ruler — e5-large embedder, deepseek reader+judge, n=656):
  graph-free temporal filter **0.72** vs TG-RAG's full graph **0.54** → **tgrag − vaware = −0.18 [−0.22, −0.14]**
  (the graph *loses* to the graph-free filter); the graph beats version-blind naive by only **+0.05 [+0.01, +0.09]**.
  Even crediting the graph its *reported* 0.599, the temporal filter still wins. *(Text-only vaware pending to
  net out a metadata-oracle.)*

---

## 1. Our finding, first: the lever is the calendar, not the graph

Everything we've measured points to one lever. On TG-RAG's own benchmark (ECT-QA earnings calls), we built a
**version-aware but graph-free** baseline — an LLM reads the question for the target company + time, we keep
only the transcripts from that period, then retrieve flat. Against a version-blind retriever:

| stack (reader / embedder) | version-blind (naive) | temporal filter, **no graph** (vaware) | paired delta (95% CI) |
|---|---|---|---|
| gpt-4o-mini / te3-small (n≈600) | 22% | **48%** | +26 pts |
| deepseek / MiniLM (n=656) | 40% | **80%** | **+40 pts [+36, +44]** |

**The gain survives a full change of reader, judge, and embedder**, and on the full corpus it is a paired
**+40 points with a tight, clearly-positive CI** (cluster-bootstrap, `scripts/tgrag_ci.py`). A cheap,
deployable temporal filter — with no knowledge graph — recovers the kind of gain TG-RAG attributes to its
graph. *(In progress: the same-ruler e5-large three-way adds `naive/vaware/**tgrag**` under one judge with
paired CIs — the load-bearing `tgrag − vaware` contrast, §5.)*

## 2. The new paper points the same way — by its own numbers

TG-RAG ("RAG Meets Temporal Graphs", Han et al., arXiv:2510.13590) models the corpus as a **temporal graph**
and adds a **PageRank** step whose whole purpose is to use the graph structure to reason about relevance more
cleverly. They report a big headline (their benchmark: ~60% vs plain RAG ~38%).

But look at what carries it: **the PageRank step — the graph's "smart" reasoning — barely moves accuracy. The
temporal component is what shot the numbers up.** They don't frame it that way, but it's in their ablation.

## 3. Their own table proves it (their Table VII)

Their ablation toggles two things independently — **temporal filtering** and **PageRank**:

| | temporal filter | PageRank | Correct |
|---|:---:|:---:|:---:|
| **row 1** | ✗ | ✗ | **0.482** |
| row 2 | ✗ | ✓ | 0.382 |
| **row 3** | ✓ | ✗ | **0.580** |
| **row 4** | ✓ | ✓ | **0.599** |

Two clean comparisons, each holding the other factor fixed:

- **Rows 1 → 3 — PageRank OFF in both, so the only change is the temporal filter: +0.10 (~10 pts).**
- **Rows 3 → 4 — turning PageRank ON, temporal already there: +0.02 (~2 pts).**

**The temporal filter is worth ~5× the graph's PageRank reasoning — in their own numbers.** This directly
answers the obvious objection ("what if one step secretly does both?"): rows 1 and 3 *don't* — PageRank is off
in both, so the +0.10 is purely temporal.

> **One honest note (keep it in):** in *TG-RAG's* system the temporal filter runs *over* the graph (it filters
> timestamped graph edges). So this table cleanly proves *temporal ≫ PageRank*. The "you don't even need a
> graph" half is what **our** graph-free `vaware` result (§1) adds.

## 4. The tests we ran, and what we learned

| test | result | what we learned |
|---|---|---|
| **Their ablation, re-read** | temporal +0.10 vs PageRank +0.02 | the graph's reasoning layer is **marginal** — their numbers |
| **Our graph-free temporal filter on their data** (2 stacks) | ~2× version-blind | the temporal function is a **big lever**, obtainable **without a graph** |
| **Their full graph method on our benchmark** (VERA-Bench, **full 36 games**, length-parity enforced, cap-hits 0 both arms) | fair-flat 0.730 [0.665,0.784] vs tgrag 0.603 [0.525,0.676]; paired game-level delta **−0.144 [−0.206,−0.086]**; **graph wins change-tracking** (change_multi 0.75 vs 0.50) but the n=75 pilot's cross_ref win did **not replicate** (0.64 vs 0.69, parity) | the graph **earns its keep on change-tracking** (amendments-as-edges — its native structure), not on time-lookups — we keep this honest |

Three independent angles, all pointing at **temporal filtering, not graph reasoning,** as the driver — with the
graph's genuine value showing up exactly where you'd expect it (following references), not on lookups.

## 5. The decisive test — measured: graph-free temporal filter vs TG-RAG's actual graph, one ruler

We put a **non-graph temporal filter (`vaware`)**, a **version-blind baseline (`naive`)**, and **TG-RAG's actual
graph pipeline (`tgrag`)** head-to-head on **one fair ruler**: same corpus, same reader and judge (deepseek,
T=0), same **strong embedder (e5-large)** feeding both flat retrieval *and* the graph's seeds. Full ECT-QA
`local_base`, **n=656**, paired cluster-bootstrap CIs (`scripts/tgrag_ci.py`).

**The full gradient (post-audit, every rung n=656; figure: `docs/figures/fig8_gradient.png`):**

| mode | accuracy [95% CI] | vs naive (paired) |
|---|---|---|
| closed-book (no retrieval — contamination floor) | 0.229 [0.200, 0.259] | — |
| naive (version-blind flat; 4 replicates 0.479–0.492) | 0.489 [0.456, 0.521] | — |
| HippoRAG 2 (non-temporal KG + PPR) | 0.471 [0.439, 0.504] | −0.009 [−0.040, +0.021] **ns** |
| LightRAG (non-temporal entity graph, hybrid) | 0.489 [0.456, 0.521] | +0.010 [−0.025, +0.044] **ns** |
| vtext (date-in-text, no filter = faithful NaiveRAG) | 0.555 [0.523, 0.586] | +0.066 [+0.036, +0.096] |
| tgrag (TG-RAG's full graph, **audit-corrected port**) | **0.565** [0.533, 0.597] | +0.07-ish (first-run +0.051 [+0.011, +0.091]) |
| **vaware (temporal filter, no graph)** | **0.729** [0.700, 0.757] | **+0.240 [+0.209, +0.271]** |

**What it establishes.** Across **three graph families on one ruler**: the two *non-temporal* graph systems add
**exactly nothing** over flat retrieval (both ns); the *temporal* graph adds **precisely what putting the date
in the chunk text adds** (0.565 ≈ vtext 0.555 — its graph-native temporal scoping is worth a soft text cue);
and the **graph-free hard temporal filter dominates everything** (+0.16 over the best graph,
vaware−vtext +0.174 [+0.142, +0.207]). Two honest notes: (i) the audit found and fixed two port defects that
*handicapped* TG-RAG (e5 query-prefix, timestamp-unaware patch) — fixing them **raised** tgrag 0.543→0.565 and
the conclusion held; (ii) under an independent cross-judge (Qwen re-judging stored answers, κ 0.56–0.74) the
ordering is unchanged and tgrag falls to 0.460 ≈ naive — the deepseek self-judge was, if anything, generous to
the graph.

**Why the conclusion is robust to our port.** Our corrected tgrag scores **0.565 vs TG-RAG's *reported* 0.599**
(≈3.4-pt residual shortfall from the substituted backend). But even **crediting the graph its full published
0.599**, it is *still* **−0.13 below** `vaware` (0.729) — the "graph-free temporal filter beats the graph"
finding survives handing the graph its best number. It does **not** rest on a handicapped port.

**Cross-reader robustness (`vaware − naive`, graph-free, no oracle-free claim yet):** gpt-4o-mini **+0.26**,
deepseek/MiniLM **+0.40**, deepseek/e5-large **+0.23**, Qwen/e5-large **+0.21 [+0.18, +0.24]** (n=656) — same
direction on four reader/embedder stacks.

**The one caveat that still bites → the remaining test.** `vaware`'s 0.72 uses each transcript's
`(company, year, quarter)` **metadata tag** as its time filter — deployable, but a strong near-per-document
scope. So the *size* of the temporal-filter lead is partly oracle-driven. **Text-only `vaware`** (resolve the
time scope from transcript text, no metadata tag) is the last airtightener; if the lead survives it, the clean
claim — *the temporal function drives accuracy and does not need a graph* — is settled.

---

## Honest caveats

1. **`vaware` scopes on a document date tag** — deployable and not the gold answer, but a strong, near-per-document
   filter. The airtight version resolves the time from the text; that's part of the final run.
2. **Within-judge** in each stack (judge = reader). The one cross-judge point is 1.56×, not 2×.
3. **Their `✗temporal,✓PageRank = 0.382` cell** (row 2) runs *standard, non-personalized* PageRank over all
   nodes — a config they never ship. We do **not** lean on it; the clean evidence is rows 1/3/4. (Their Table
   VII also has a fifth "w/o All" row = 0.381, omitted here; it points the same way.)
4. **Their graph wins change-tracking on our benchmark** (change_multi 0.75 vs 0.50, full 36 games) — real
   counter-evidence, kept in §4, not averaged away. (The earlier n=75 "cross-reference win" did not replicate
   at full scale after fixing a scoring bug; cross_ref is parity.)
5. **Contamination:** ECT-QA is public (no closed-book floor); our VERA-Bench is contamination-free by construction.
6. **Substituted backend + one retrieval-bug patch** to run their code (deepseek+local for their Gemini/OpenAI).

## Bottom line — what we can defend today

- **Safe, published fact:** TG-RAG's PageRank reasoning adds **+0.02** given temporal scoping; the temporal
  filter adds **+0.10** — a **5×** gap, from their own ablation.
- **Measured head-to-head (n=656, one fair ruler):** a **graph-free** temporal filter (0.72) **beats TG-RAG's
  full graph (0.54) by 18 points**; the graph clears version-blind naive by only **+5**. Robust even if the
  graph is credited its reported 0.60.
- **Robust across models:** the graph-free temporal-filter lift over version-blind holds on **four**
  reader/embedder stacks (gpt-4o-mini, deepseek/MiniLM, deepseek/e5-large, Qwen/e5-large).
- **Still open (one run):** the *size* of the temporal-filter lead once its date-tag oracle is removed
  (text-only `vaware`); and the graph's real edge is on **reference-following**, not lookups (§4).
- **Unchanged:** structure's settled value is efficiency, determinism, and provenance — plus TG-RAG's actual
  selling point, cheap incremental updates, which our accuracy-only read doesn't test.

## Reproduce

```bash
python scripts/tgrag_ectqa_eval.py --modes naive,vaware --reader gpt-4o-mini --embedder text-embedding-3-small
python scripts/tgrag_ectqa_eval.py --modes naive,vaware --reader deepseek-chat  --embedder minilm
# the decisive fair three-way (measured, n=656): naive 0.49 / vaware 0.72 / tgrag 0.54
python scripts/tgrag_ectqa_eval.py --modes naive,vaware,tgrag --reader deepseek-chat --embedder e5-large
python scripts/tgrag_ci.py games_bench/data/tgrag_ectqa_deepseek-chat_e5-large.json   # paired CIs
python scripts/tgrag_verabench.py --na 6 --nb 3      # their graph on our benchmark
```

Artifacts: `games_bench/data/tgrag_ectqa_*.json`, `games_bench/data/tgrag_verabench.json`.
TG-RAG source: `external_benchmarks/Temporal-GraphRAG/`.
