# A Contamination-Free *Diagnostic* Benchmark for Temporal Versioned-Rule Question Answering, and a Fair-Baseline Study of Where Structure Helps

**Kamil Sabbagh**

---

## Abstract

Question answering over **versioned, amended rule systems** — statutes, regulations, technical standards,
game rulebooks — requires reasoning about *which version was in force when*, *what an amendment changed*, and
*what a clause refers to*. Two obstacles block honest measurement. First, real legal corpora appear in
language-model pretraining data, so apparent competence may be memorization rather than reading. Second, a
recurring claim that structured or graph-based retrieval is *necessary* for multi-hop and reference questions
is rarely tested against *fair* baselines. We contribute **VERA-Bench**, a contamination-free, fully
controllable generator of versioned-rule corpora with **deterministic, event-sourced gold answers** and a
paraphrase-tolerant but version-discriminative scorer. We position it as a **controlled diagnostic
instrument** — synthetic by design (for contamination-freeness and *parametric difficulty*), anchored by a
real multi-statute slice (141 questions across five UK Acts, with our engine reproducing the official
as-held text) for external reference — not a deployable legal-QA dataset. Using it, we run a careful,
self-correcting study
across six settings and a suite of fair baselines: a full-context language model, flat retrieval at a
matched budget, route-then-retrieve, a **real** agentic iterative retriever, text-to-SQL, and a structured
temporal index. Our central finding is a **well-controlled negative result**: across every setting — version
lookups, multi-hop at a fair budget, corpus aggregates, and even cross-document scoping — a structured index
(whose typed edges we *induce from the clause text*) provides **no capability the strongest fair baseline
lacks**, matching both recall-in-context and end-to-end answer accuracy — the latter **equivalent within a
±10% TOST margin** across two independent readers at full 36-game scale (not merely overlapping CIs), with a
small but statistically significant structured edge (+3.9 points pooled) localized to reference-following
categories.
We corroborate this by running a **published graph-RAG** (**HippoRAG**) natively on all 36 games: it matches
dense retrieval at finding the right rule, and its version-blindness — not any lack of structure — is what
fails it on versioned questions.
As a secondary probe we also run a publicly-available version-*aware* **prototype** (VersionRAG), which
likewise trails the exact structured index but under caveats we state openly (§8). The transferable finding is that
apparent "structure wins" results reduce to weak-baseline artifacts once budget, routing, and agent
scaffolding are matched (a cross-document gap of 35% closed to 98% under a competent agent). Structure's
genuine value is therefore not capability but **efficiency** (zero query-time LLM calls versus several for an
agent), **determinism**, and **verifiable provenance** — which matter for high-stakes settings. Because these competent baselines near-saturate the
standard settings, we show the generator's *parametric difficulty* can drive a fair reader below ceiling on
demand (exact aggregation at scale: 100%→0%), demonstrating the instrument still discriminates *system*
quality — though, consistent with our central result, not in structure's favor.
To keep the instrument meaningful as models and context windows grow — the corpus is deliberately small
enough that a full-context reader saturates the standard settings — we design it to be
**saturation-resistant** (§7): difficulty is a controlled *parameter* rather than a fixed dataset, so we
report accuracy as a function of corpus size and summarize each system by an **effective corpus size** (the
scale at which it falls below a fair short-context baseline); we rank systems on **context-invariant** hard
tracks (exact aggregation, near-duplicate version disambiguation, deep temporal multi-hop) where a larger
context window does not help; we score them on a **multi-axis** leaderboard (accuracy, token/latency cost,
provenance, determinism) rather than accuracy alone; and we refresh a hidden test from new generator seeds so
the leaderboard resists contamination and overfitting. We
release the benchmark and fair-baseline protocol so "structure helps" claims can be measured honestly — a
fair-baseline map of the temporal/versioned-retrieval setting that, to our knowledge, did not previously
exist.

---

## 1. Introduction

Legal and regulatory text is **versioned**: provisions are enacted, amended, repealed, re-enacted, and
renumbered over time, and they **cross-reference** one another — often *implicitly* ("the standard sanction",
"the tie-break value") rather than by an explicit section number. Answering *"what was the penalty for X as
the rules stood in 2014?"* requires resolving (a) the point-in-time version and (b) any references, both of
which are temporal and structural rather than surface-lexical.

Measuring whether systems can do this honestly is hard for two reasons.

**Contamination.** Real statutes and famous game rules are in pretraining corpora, and language models
memorize and exploit such text (Carlini et al., 2023; Magar and Schwartz, 2022). A model may therefore
answer correctly from memory rather than from the provided context, inflating apparent competence — a
now-recognized threat to benchmark validity (Golchin and Surdeanu, 2024; Jacovi et al., 2023).

**Unfair baselines.** Structured and graph retrieval are widely reported to *improve* multi-hop and
reference QA (Edge et al., 2024; Gutiérrez et al., 2024), and are often *treated* as needed for it. In our
own early experiments a strong "structure is necessary" reading appeared true — and then dissolved under
fair baselines. Concretely (and we trace each case in §6.2–6.6): an apparent "implicit multi-hop 0% vs 100%"
gap turned out to be a *top-1 retrieval cap* on the baseline (it ties the graph at a matched budget of five;
§6.2); a "scale-dependent" win turned out to be a *document-routing* advantage the graph got for free (a
route-then-retrieve baseline closes it; §6.3); and a cross-document "capability gap" turned out to be an
*under-engineered agent* (a naive ReAct agent scored 35%, a competently-scaffolded one 98%; §6.6). This
mirrors a well-documented pattern in multi-hop QA, where apparent reasoning gaps are often artifacts of weak
baselines and disconnected reasoning rather than genuine capability (Min et al., 2019; Chen and Durrett,
2019; Trivedi et al., 2020).

This paper addresses both. We build a generator of **invented** versioned-rule corpora — contamination-free
by construction — with deterministic gold, and use it to ask, rigorously and adversarially: **where, if
anywhere, does structure provide a capability that a fair baseline lacks?**

**Contributions.**
1. **VERA-Bench**, a contamination-free, event-sourced generator of versioned-rule corpora with nine
   temporal and structural question categories, deterministic gold, and an audited paraphrase-tolerant
   scorer (§4).
2. A **fair baseline suite** for temporal versioned-rule QA (§5).
3. A **self-correcting, six-setting study** (§6) with a precise negative conclusion: on every setting — version
   lookups, multi-hop, aggregates, and cross-document scoping — a competent fair baseline matches structure,
   so "structure is necessary" is consistently a weak-baseline artifact (we demonstrate this on our *own*
   work, where a naive agent's 35% became 98% under a fair agent). Structure's real value is efficiency,
   determinism, and verifiable provenance. We map exactly where structure does and does not help.
4. A **saturation-resistant leaderboard design** (§7) that keeps the instrument discriminative as models and
   context windows scale — the standard settings are deliberately saturable, so difficulty is a controlled
   *parameter*: parametric corpus scaling with an **effective-corpus-size** metric, **context-invariant** hard
   tracks (aggregation, version disambiguation, deep multi-hop), a **multi-axis** (accuracy / cost /
   provenance / determinism) ranking, and a **regenerable hidden test**. This turns "a bigger context window
   trivially wins" from a validity threat into the axis being measured.

We explicitly do **not** claim a structured method that beats strong baselines; the value is the instrument
and the honest map.

---

## 2. Related work

**Retrieval-augmented generation, and its evaluation.** RAG and dense retrieval (Lewis et al., 2020;
Karpukhin et al., 2020) ground generation in retrieved passages; KILT (Petroni et al., 2021) standardized
knowledge-intensive evaluation, and BEIR (Thakur et al., 2021) the zero-shot retrieval side. A recent line
evaluates RAG *systems* directly — RAGAS (Es et al., 2024), ARES (Saad-Falcon et al., 2024), RGB (Chen et
al., 2024), and the comprehensive CRAG (Yang et al., 2024) — and temporal *freshness* is targeted by FreshQA
(Vu et al., 2024). VERA-Bench is complementary: rather than scoring a fixed RAG pipeline, it is a
*contamination-free generator* that lets any retrieve-then-read system be measured under controlled
temporal/versioned conditions, with deterministic gold and a fair-baseline protocol; version-aware retrievers
(e.g. VersionRAG) are exactly the systems it is built to host (§8).

**Text-to-SQL and structured QA.** Spider (Yu et al., 2018) and BIRD (Li et al., 2023) answer aggregates and
joins over a known schema; our aggregate and structural-predicate questions are temporal extensions, and we
treat text-to-SQL as a *peer* structured baseline rather than a competitor to beat.

**Temporal QA and time-aware models.** TimeQA (Chen et al., 2021), StreamingQA (Liška et al., 2022),
SituatedQA (Zhang and Choi, 2021), time-aware language models (Dhingra et al., 2022), and temporal KGQA
(Saxena et al., 2021) address point-in-time and time-scoped questions; VERA-Bench adds explicit
**amendment-event** and **cross-reference** structure on a version timeline.

**Multi-hop and graph/agentic retrieval.** Multi-hop QA benchmarks (Yang et al., 2018; Ho et al., 2020;
Trivedi et al., 2022) and graph/agentic retrievers — graph-RAG global search (Edge et al., 2024), HippoRAG
(Gutiérrez et al., 2024), self-ask (Press et al., 2023), ReAct (Yao et al., 2023), IRCoT (Trivedi et al.,
2023), and HyDE-style query reformulation (Gao et al., 2023) — target multi-hop and global-aggregate
retrieval. We use **agentic iterative retrieval with query reformulation** as a first-class baseline; it
closes most apparent "structure wins" gaps. A parallel literature shows such gaps are often baseline
artifacts (Min et al., 2019; Chen and Durrett, 2019; Trivedi et al., 2020), and that long-context reading
itself is uneven (Liu et al., 2024).

**Controllable / synthetic reasoning benchmarks.** Contamination-free, fully-specified generators have a
long history — bAbI (Weston et al., 2015), CLUTRR (Sinha et al., 2019), RuleTaker (Clark et al., 2020), and
ProofWriter (Tafjord et al., 2021). VERA-Bench follows this tradition for the temporal-legal versioning
setting. Concurrent work uses knowledge-graph-driven generation to *maximize* difficulty beyond the
human-authoring ceiling (LoHoSearch; Zhao et al., 2026); we take the complementary stance — controlling
difficulty *parametrically* to isolate whether structure helps, deliberately keeping an easy floor so the
fair-baseline comparison is unconfounded, and dialing difficulty up on demand (§7).

**Legal NLP and RAG benchmarks.** LegalBench (Guha et al., 2023), CUAD (Hendrycks et al., 2021), ContractNLI
(Koreeda and Manning, 2021), and LegalBench-RAG (Pipitone and Alami, 2024) provide real-data anchors; we use
a real multi-statute anchor (five UK Acts) for external validity but make the contamination-free synthetic corpus the object of
study.

Positioning: VERA-Bench is a *controlled diagnostic benchmark for temporal versioned-rule QA, plus a fair-baseline
study*. Its novelty is not any single ingredient — controllable generators, temporal QA, and contamination-free
regeneration all exist — but their *combination* for the versioned-rule setting, made explicit in Table A: an
event-sourced amendment log with implicit cross-references, deterministic LLM-free point-in-time gold,
parametric difficulty, and a shipped fair-baseline protocol. No prior benchmark provides all of these.

*Table A. Capability delta vs. representative prior benchmarks (✓ full, ~ partial, ✗ none).*

| capability | TimeQA | StreamingQA | CronKGQA | CLUTRR | LiveBench | **VERA-Bench** |
|---|---|---|---|---|---|---|
| contamination-free (invented content) | ✗ | ✗ | ✗ | ✓ | ✓ | **✓** |
| point-in-time **version** resolution | ~ | ~ | ✓ | ✗ | ✗ | **✓** |
| **amendment-event log** (what an edit changed) | ✗ | ✗ | ✗ | ✗ | ✗ | **✓** |
| **implicit** cross-references (by concept, no §-number) | ✗ | ✗ | ✗ | ~ | ✗ | **✓** |
| parametric difficulty / scale dial | ✗ | ✗ | ✗ | ~ | ~ | **✓** |
| deterministic, **LLM-free** gold | ~ | ~ | ✓ | ✓ | ~ | **✓** |
| shipped **fair-baseline protocol** | ✗ | ✗ | ✗ | ✗ | ✗ | **✓** |

The scoring is deliberately conservative about the near-misses. CronKGQA gets **✓** on version resolution
(it answers over temporal KG fact-validity intervals) but **✗** on *amendment-event log* because it models
fact *validity windows*, not the edit operations (insert/revise/repeal/renumber) that produced them. LiveBench
gets **~** on LLM-free gold (some of its tasks are deterministic, others use model-graded answers) and **~**
on parametric difficulty (it refreshes contamination-free items but does not expose a difficulty *dial*).
CLUTRR gets **~** on implicit references (its kinship relations are latent but not versioned cross-references)
and on parametric difficulty (reasoning-chain length is tunable). The point is not that each prior is uniformly
weak — several are strong instruments — but that **none provides the full conjunction** for the versioned-rule
setting.

Its contribution is thus the contamination-free, parametrically-controllable instrument plus the honest map of
where structure does and does not help — not a new retrieval method or a deployment dataset.

---

## 3. The contamination problem, and our response

A model with **no access to the corpus** (closed-book) should be unable to answer VERA-Bench questions,
because the corpora are invented: novel entities, novel values, novel amendment histories. We verify this on
a matched-difficulty closed-book test: simple single-fact questions about *real, famous* rule systems are
answerable from memory (high closed-book accuracy), whereas the *invented* VERA-Bench questions sit at the
floor (≈ 0% closed-book). That gap is the contamination the benchmark removes — any in-context score on
VERA-Bench reflects *reading*, not *recall*.

We also audited the **scorer**, a frequent silent source of inflated numbers. A naive language-model judge
(Zheng et al., 2023) produced a high false-positive rate; we therefore use a deterministic, audited
containment scorer (§4.4), in the exact-match tradition of span-QA evaluation (Rajpurkar et al., 2016), and
report its constructed-case false-positive and false-negative behavior.

---

## 4. The benchmark

### 4.1 Corpus model: an event-sourced versioned rulebook

Following the controllable, fully-specified benchmark-generator tradition (Weston et al., 2015; Sinha et
al., 2019; Clark et al., 2020), a corpus instance ("game") is a **rulebook built from an event log**, not
free text. A base tree of clauses plus a list of amendments is replayed into a versioned store, so the
point-in-time text of any clause at any version is recoverable. Clauses carry typed **cross-reference edges**. Two structurally distinct **families**
with different role-graphs prevent single-template overfitting; reference-chain depth varies (2–3); each
question is drawn from at least three surface templates and additionally carries paraphrases.

Figure 1 shows a single clause's gold value evolving across editions under successive amendments — the
"versioned" signal a system must track.

![Fig. 1](figures/fig1_timeline.png)

*Figure 1. A versioned clause. The point value defined by §1.1.2 of one rulebook changes across editions as
amendments take effect (vertical lines). A point-in-time question must return the value in force at the
asked date, not the latest text.*

### 4.2 Question categories (with real examples)

Nine categories span version-time, reference-following, and structure. Each question carries machine-readable
fields — `target` (the answer clause), an optional `pointer` (the referring clause), and a `selector`
(`amendment #N`, `as_of <year>`, or `active`) that fixes the version.

| category | tests | real query | target @ selector |
|---|---|---|---|
| `as_of_multi` | point-in-time lookup | "what did one stacked kiln score … in force in **2036**?" | §1.1.2 @ 2036 |
| `change_multi` | what an amendment set | "**Amendment No. 2 of 2020** revised the value — to what?" | §1.1.2 @ amend 2 |
| `relative_date` | version *before* an event | "…immediately **BEFORE Amendment No. 2** took effect?" | §1.1.2 @ 2017 |
| `cross_ref` | follow one reference | "what is the **sanction for toppling a rival's kiln**?" | §3.2.2 |
| `temporal_cross_ref` | reference **+** version | "in force in **2026**, … value used by the **tie-break rule**?" | §1.1.2 @ 2026 |
| `temporal_multi_hop` | two hops **+** version | "in **2034**, the purse was 3× the tie-break value … what value?" | §1.1.2 @ 2034 |
| `stop_early` | *anti*-over-traversal (answer is the located clause's own text) | "state the terms of the rule that **establishes the purse itself**" | §2.1.2 |
| `reenact_current` | identity across **renumbering** | "current rule allowing a panner to **remake a spoiled pan**?" | §3.2.5 |
| `reenact_history` | the *old* rule before re-enactment | "was there a remake rule **in 2014**, and what was it?" | §3.2.1 @ 2014 |

References come in **explicit** (the text prints "section 1.1.2") and **implicit** (by concept: "the standard
sanction for a breach", "the championship valuation") variants; implicit is the realistic default.

### 4.3 Gold derivation (deterministic, no language model)

Gold is a pure function of the event log: resolve the selector to a version, then return the rendered text of
the `target` clause at that version. No model participates, so gold is correct by construction and exactly
reproducible. For example, a two-hop question asked *as of 2034* resolves to the version in force in 2034 and
returns that clause's text verbatim.

### 4.4 Scoring (paraphrase-tolerant, version-discriminative)

For each item we build an accept specification and score an answer by normalized containment (lowercase,
**number-words mapped to digits**, punctuation stripped). There are two principal kinds.

- **Value items** (the asked fact is a number): the accept variants are the number *anchored to its noun*
  ("4 point" / "four point") plus a discriminative span. "Four points" and "4 points" both pass; a paraphrase
  passes; a bare digit is excluded (it would false-positive on sibling clauses); an answer that omits the
  number fails.
- **Span items** (the answer is clause wording, e.g. `stop_early`, `reenact_*`): pass on any *discriminative
  span* (the shortest n-gram unique to the gold among all other clause texts) **or** at least 60% of the
  gold's distinctive content words — paraphrase-tolerant while siblings and wrong-version answers fail.

Two properties are verified on every item (the gold passes, an independent paraphrase passes, a wrong
answer fails):

1. **Version-discriminative.** The "other texts" set includes *other versions of the same clause*, so an
   answer carrying only the wrong version's wording fails — a date-blind system cannot pass point-in-time
   questions on shared wording.
2. **Length-capped.** Answers beyond a length cap (300 normalized tokens) score as incorrect, which blocks
   whole-corpus dumps beyond that length.

**Scope of these guarantees (a documented limitation).** The scorer is robust to *paraphrase* and to
*wrong-version substitution* — both verified per item — but it is **not adversarially robust**: containment
is one-directional, so an uncooperative submitter could pass by *version-hedging* (concatenating several
versions of the target clause) or by *value enumeration* (listing many candidate values), both of which fit
under the length cap. Repeal items are additionally *negation-blind*: they accept on bare repeal-marker
keywords, so an answer that asserts the opposite while containing a marker ("No, that rule was never
*removed*; it remains in force") passes. No system evaluated in this paper emits such answers — every reader
is prompted for a single concise answer — so the reported numbers are unaffected; hosted-leaderboard
submissions, however, would need the stricter negative checks we describe in §8.

### 4.5 Dataset statistics

The default release (the `VERA-Bench-v4` generator, two families, fixed seed) contains:

| quantity | value |
|---|---|
| corpus instances ("games") | 36 (family A: 24, family B: 12) |
| articles (latest version) | ≈ 450 |
| distinct clause-versions (embedded units) | 2,340 |
| mean clause length | 20.6 words (max 54) |
| amendments (total / mean per game) | 161 / 4.5 |
| reference-chain depth | depth-2: 27 games, depth-3: 9 games |
| implicit-cross-reference games | 11 / 36 |
| questions (total) | 350, plus 192 paraphrase variants |

Per-category question counts: `as_of_multi` 84, `change_multi` 60, `temporal_multi_hop` 60, `cross_ref` 36,
`temporal_cross_ref` 36, `stop_early` 24, `relative_date` 24, `reenact_current` 13, `reenact_history` 13.
The generator is parametric: corpus size, chain depth, amendment count, and implicit-reference rate all scale
on demand for stress regimes (§6.3–6.6). Data and code are released under permissive licenses (CC-BY-4.0 for
data, MIT for code) with an accompanying datasheet and Croissant metadata.

---

## 5. Baselines (a fair suite, not a strawman)

| system | how it answers |
|---|---|
| **full-context LM** | the whole corpus (or game) in context → answer. The *ceiling* while the corpus fits the window. |
| **BM25 (lexical) @k** | top-k clauses by Okapi BM25 (version-resolved) → reader. The classic lexical-IR reference point. |
| **flat retrieval @k** | top-k clauses by dense similarity (version-resolved) → reader. *Single-shot.* |
| **route-then-retrieve** | route to the document, then within-document top-k → reader. |
| **agentic iterative retrieval** | reformulate / decompose the query; multi-hop retrieve → reader. |
| **text-to-SQL / structured index** | compile to a query over a temporal relational schema (peer structured baseline). |
| **structured graph index** | typed-edge traversal + version resolution + aggregation. |
| **HippoRAG (published graph-RAG)** | a real, published system — LLM-OpenIE entity KG + Personalized-PageRank retrieval — run natively (§6.2). |
| **VersionRAG (version-aware prototype)** | a publicly-available version-*aware* RAG *prototype* — version graph (Neo4j) + change vectors (Milvus) over per-edition docs — run natively as a secondary probe (§6.2). |

We include **BM25** (Okapi, *k*₁=1.5, *b*=0.75) as the standard lexical-retrieval reference so the study
does not rest on a single dense encoder. It is a *weaker* fair baseline than dense retrieval on this
corpus (§6.2), which is informative in two ways: it shows the benchmark **discriminates retrievers** rather
than saturating for all of them, and it confirms that when we report structure tying "the strongest fair
baseline" we mean the dense/routed retriever, not a lexical strawman.

The baselines instantiate standard methods: flat retrieval follows dense retrieval and RAG (Karpukhin et
al., 2020; Lewis et al., 2020); the agentic retriever follows self-ask / ReAct / IRCoT with HyDE-style query
reformulation (Press et al., 2023; Yao et al., 2023; Trivedi et al., 2023; Gao et al., 2023); the structured
index follows text-to-SQL (Yu et al., 2018; Li et al., 2023) and graph-RAG (Edge et al., 2024; Gutiérrez et
al., 2024). All retrieval systems share one encoder, one audited scorer, and a matched budget *k* where
compared. We report cluster-bootstrap 95% confidence intervals over corpus instances.

**Implementation details.** Retrieval uses the `all-MiniLM-L6-v2` sentence encoder with cosine similarity
and budget *k* = 5; the version-resolved clause text is what each system embeds and returns. The reader
(L2) and the agentic baseline use gpt-4o at temperature 0; extraction (§6.5) is evaluated with gpt-4o and
deepseek-chat. The agentic baseline (§6.6) is a ReAct-style loop that issues up to five of its own search
queries (each returning the top-8 snippets) before a forced final answer. The structured graph uses typed
edges that are either *induced from text* (the realistic system, reported as the headline) or *curated*
(an oracle ceiling). Free-text answers are scored by the same audited containment scorer as everything else.

---

## 6. Findings

We ran a self-correcting study; several of our own scoring and throughput artifacts were caught and
corrected along the way, and we report them openly. The six settings below (§6.1–6.6) converge on one conclusion.

### 6.1 The full-context model is unbeatable in-context

When the data fits in the prompt and the model has tokens to enumerate, a frontier model solves
point-in-time lookups, multi-hop, composition, supersession, provenance, and composite counting. **We do not
claim a capability win over a full-context model on in-context tasks.** Structure's potential value is
therefore elsewhere: scale (a corpus too large to dump, where even long-context reading degrades; Liu et
al., 2024), efficiency, and verifiable guarantees.

### 6.2 Retrieval: structure ties fair retrieval at a matched budget

An early headline — *"implicit multi-hop: similarity 0% vs graph 100%, so structure is necessary"* — was an
**evaluation artifact**: the similarity baseline had been capped at the single top result while only the
graph was allowed to traverse. This is precisely the class of weak-baseline / disconnected-reasoning artifact
documented in multi-hop QA (Min et al., 2019; Trivedi et al., 2020). At a matched budget of five passages
the gold answer clause is in the retrieved set essentially always, and (dense) flat retrieval ties the graph
(Figure 2).

**A lexical baseline, and what it reveals.** The *dense* retriever is the strongest single-shot baseline, but
it is not the only fair one. We also run **BM25** (Okapi) at the same budget *k*=5. BM25 is markedly *weaker*
here — OVERALL recall **59% [55–65]** vs dense **96% [94–98]** and structured **99% [98–100]** — collapsing on
`temporal_multi_hop` (**13%**) and lagging wherever the query is paraphrased away from the clause wording
(`change_multi` 48%, `temporal_cross_ref` 66%), because lexical overlap cannot bridge paraphrase and reference
hops. This is not a negative for the benchmark but a validity check with two payoffs: (i) the instrument
**discriminates retrievers** (BM25 < dense < structured), so it is not trivially saturated by every method;
and (ii) it establishes that our "structure ties the strongest fair baseline" claim compares structure against
the *dense/routed* retriever, not a lexical strawman. The one category where BM25 is competitive with dense —
`cross_ref` (**77%** vs 75%), both still below structured's 97% — is exactly the residual we treat with
caution (§6.3, §6.7).

**A published graph-RAG, run natively.** To test the structure claim against a *real* system rather than only
our own induced index, we run **HippoRAG** (Gutiérrez et al., 2024) — LLM-OpenIE entity-KG construction plus
Personalized-PageRank retrieval — natively on VERA-Bench (its own gpt-4o-mini + text-embedding-3-small; all
**36 games**, template phrasings, *k*=5), scored by the **same** audited scorer against dense flat, BM25, and
the structured index computed on the identical items. (All four systems are scored here on the same 6
retrieval categories, *n* = 300 — matched to HippoRAG; the OVERALL dense/BM25 recalls in this paragraph, 94%
and 62%, are on this subset, versus 96%/59% over all 9 categories above.) Two findings. **(i) With a shared
version resolver** — the version handling every fair-suite system receives — HippoRAG's graph retrieval
**matches dense** at finding the right rule, within overlapping intervals: OVERALL recall **91% [86–95] vs 94%
[91–97]** — if anything marginally *lower*, and well above BM25 (62%) but below structured (100%, by exact
selection). A published graph-RAG thus adds **no retrieval capability** over dense at a matched budget; the one
category where its entity graph helps is `cross_ref` (**91% [83–100]** vs dense **75% [61–88]**) — consistent
with the same reference-following residual we flag in §6.3 (which we do **not** treat as a structural
capability win: a lexical BM25 baseline is competitive there too, 77%). **(ii) As-published
(version-blind)**, HippoRAG collapses on version-sensitive items — OVERALL recall **40% [34–46]**,
statistically indistinguishable from version-blind dense (39%) and far below the structured index's 100%. The
differentiator is therefore **version-awareness, not graph structure**: bolt a version resolver onto *any*
retriever and they converge (i); omit it and they fail equally (ii). This is the negative result's strongest
form — it now holds at full scale against a published graph-RAG, not merely our own index.

**A version-aware prototype, too.** HippoRAG is version-blind; a sharper probe is a *version-aware* system.
We run **VersionRAG** (Huwiler) — a publicly-available version-aware RAG *prototype* (a bachelor's-thesis
implementation, not a peer-reviewed system) that builds a version graph (Neo4j) and change vectors (Milvus)
over per-edition documents with its own LLM extraction and text-embedding-3-small — natively on VERA-Bench
(edition files rendered from the corpora; **all 36 games, 6 of the 9 categories, n = 300** — the three
reenactment/relative-date categories are omitted because VersionRAG's edition-file ingestion cannot express
clause renumbering), scored by the **same** audited, version-discriminative scorer. It returns the correct point-in-time answer on **53% (n = 300)** of
items versus the structured index's **100%**, and its accuracy tracks its query-router: strongest on direct
lookups (`stop_early` 83%) and amendment questions (`change_multi` 63%), weakest on **point-in-time**
(`as_of_multi` **36%**), where its router often retrieves latest-edition content rather than mapping the asked
date to an edition. We report this **transparently and with caveats**: the gap partly reflects VersionRAG's
router not always triggering version-selection on our natural date phrasings, so it is
behavior-on-natural-questions, not a pure capability knockout. We then probed the natural follow-up — its
**intended answer-level use** — by running VersionRAG's **full native pipeline** (retrieved content fed to its
own generator, which reconstructs the point-in-time text from the change log) on a 9-game subset (**n = 75**;
indexing uses stochastic LLM extraction, so per-game numbers vary — this subset's retrieval recall is 37%, not
the 53% above). The full pipeline reaches only **26%** — *no higher* than its own retrieval recall on that
subset and still far from the structured index (**100%**) — because reconstructing the exact as-of value from a
change log is lossy and often returns the wrong version, which the version-discriminative scorer rejects.
Notably, a version-*cued content* retrieval is **not applicable** to VersionRAG: it vectorizes only the latest
edition and reconstructs history at generation time (verified directly against its store — the content index
holds only the newest version), so the generator pass measured here *is* the fair, version-cued evaluation.
We therefore make the modest but now better-supported claim that this version-aware prototype — on natural
phrasings *and* through its own reconstruction pipeline — does not match exact selection; its version-awareness
is reconstruction-based, not a version-filterable index (`sat_versionrag_answer` artifact). GraphRAG we do not
run — version-blind, so expected to mirror HippoRAG (§8).

![Fig. 2](figures/fig2_topk_artifact.png)

*Figure 2. The "structure wins" headline was a top-1 cap. At a fair budget (k=5) flat retrieval recalls the
answer as often as the realistic (text-induced) structured graph on multi-hop; a residual remains on
`cross_ref`. Oracle (curated) edges are shown only as a labeled ceiling.*

We report two metrics. **Recall-in-context** (L1) asks whether the gold answer is present in the retrieved
passages — deterministic, no reader. **Answer accuracy** (L2) feeds those same passages to a reader (gpt-4o)
and scores the free-text answer with the audited scorer. Table 1 reports both. L2 is markedly lower than L1
(the reader does not always use a present answer — OVERALL recall 96% but answer accuracy 62% for flat retrieval),
confirming that recall is a necessary but not sufficient proxy; crucially, the *ordering* is preserved — at
both levels the fair baseline is statistically indistinguishable from the realistic structured graph, with a
residual `cross_ref` advantage for structure. The gpt-4o 10-game L2 in Table 1 is deliberately small; to move
from "overlapping CIs" to a powered comparison we ran a **multi-reader, full-36-game L2** with a
two-one-sided-tests (TOST) equivalence check. Across two independent readers (Qwen3-235B-Instruct and
deepseek-chat; *n* ≈ 290 per system per reader), fair flat@5 and the structured index are **equivalent within
the ±10% margin, with a small but statistically significant structured edge**: pooled **73% vs 77%**,
difference **+3.9 points (90% CI [+2.0, +6.1])** — the interval lies entirely within ±10%, so TOST
equivalence at the margin holds (pooled and for each reader individually), *and* it excludes zero, so the
small edge is significant: this is an equivalence-within-margin, not a tie. (The CI is the corrected
multiplicity-preserving cluster bootstrap — the `corrected_bootstrap` block of the `sat_multireader_l2`
artifact; the originally released interval, [+2.3, +5.3], collapsed resample multiplicity and was
anti-conservative — audit finding F4. The correction changes neither conclusion.) The edge is
confined to the reference-following categories — `cross_ref` **+21** and `temporal_multi_hop` **+6** — while
the other four categories agree to within ±2 points. This both corroborates §6.3 (the residual is localized
cross-reference retrieval, not a broad capability gap) and upgrades the earlier underpowered comparison to a
quantified equivalence-within-margin (`sat_multireader_l2` artifact).

*Table 1. Per-game results (families A+B); recall-in-context (L1, all 36 games) and end-to-end answer
accuracy (L2, gpt-4o reader, 10-game subset), with cluster-bootstrap 95% CIs. "structured" = graph with
edges induced from text; oracle (curated edges) shown as a ceiling.*

| | flat-RAG @1 | flat-RAG @5 (fair) | structured (induced) | oracle (ceiling) |
|---|---|---|---|---|
| **L1 recall** — multi-hop | 2 [0–6] | 96 [90–100] | 100 [100–100] | 100 |
| **L1 recall** — cross_ref | 30 [16–44] | 75 [61–88] | **97 [91–100]** | 100 |
| **L1 recall** — OVERALL | 52 [50–55] | 96 [94–98] | 99 [98–100] | 99 |
| **L2 accuracy** — multi-hop | 0 [0–0] | 60 [25–83] | 66 [33–88] | 60 [30–82] |
| **L2 accuracy** — cross_ref | 40 [10–70] | 60 [30–90] | **90 [70–100]** | 90 [70–100] |
| **L2 accuracy** — OVERALL | 40 [30–45] | 62 [41–75] | 68 [43–82] | 66 [46–82] |

### 6.3 Scale: the apparent gap is a document-routing artifact

Under cross-document distractors, single-shot flat retrieval recall drops and the graph appears to win again.
But the graph's anchor (its top result) acts as a free document *router*. Give the flat baseline the same
routing — route to the document, then retrieve within it — and the gap closes on most categories (Figure 3):
multi-hop recovers to 89% against the realistic graph's 93% (overlapping intervals), and the lookup
categories tie. **One category does not close: `cross_ref`.** There the realistic (text-induced) graph
retains **97% [91–100] vs 75% [61–88]** for routed flat retrieval — a ≈ 22-point recall gap with
near-disjoint intervals, because a cross-referenced clause can be topically dissimilar to the query and so
escapes similarity retrieval even with correct routing. This is the **clearest place our structured index
leads**, and we treat it as the paper's **main open question, not a settled win** — for three reasons we do
not hide: it is measured only against *single-shot* routed retrieval (a stronger reader or agent may close
it, as one did for cross-document scoping in §6.6); at the *answer* level it rests on a small L2 sample
(cross_ref n = 10, §8); and a lexical BM25 baseline is already competitive with dense retrieval here (77% vs
75%, §6.2), suggesting the gap is about *retrieval relevance* (semantically-dissimilar-but-relevant passages)
more than about *structure* per se. We report it prominently and revisit it in §6.7, but do not lean on it as
evidence that structure adds capability.

![Fig. 3](figures/fig3_routing.png)

*Figure 3. Under scale, routing closes the gap on lookup and multi-hop categories, but `cross_ref` keeps a
residual (induced 97% vs routed flat 75%) that may itself be baseline-limited — an open question (§6.3), not
a settled structural win. The "scale-dependent win" on the other categories was a routing artifact.*

### 6.4 Corpus-scale aggregates: flat retrieval fails, but text-to-SQL and a cache-agent solve it

Some questions are **global reductions** ("which clause has the most amendments?"). Their answer is *not a
retrievable passage* — amendment count is metadata, not content — so flat retrieval cannot surface it: across
phrasings and seeds the gold clause ranks deep in the similarity order (roughly 200–315 of ~450 clauses),
never in any plausible top-k. A structured index returns it exactly. **However**, this is a textbook
"use an index" result: a text-to-SQL baseline over a temporal schema solves it, and an amortized-cache agent
builds a `(clause, amendment-count, references)` sidecar in a single map-reduce scan and then answers all
aggregate queries cheaply. This is therefore *not* a capability win for structure — only "precompute an
index," which is known. (We also found, and fixed, that superlative gold can be a tie and must be scored as a
set.)

### 6.5 Extraction: a frontier model resolves implicit cross-references

We had isolated implicit cross-reference **extraction** — linking "the standard sanction" to the clause that
defines it, with no section number — as the candidate open problem; a heuristic cue-linker fails on
held-out phrasings authored to avoid its cue lexicon (0 of 20 in the controlled run reported here;
consistent with a broader 0/43 estimate over more held-out phrasings). But because references are
**document-local** (a clause refers within its own rulebook, about 500 tokens), a frontier model resolves
them by reading comprehension. On the 20 *held-out* implicit edges, **two independent models** resolve them
**20 of 20 (100%)** each — gpt-4o and deepseek-chat — versus the cue-linker's 0 of 20; explicit and
in-distribution controls behave as expected (Figure 4). We caveat this strongly: it is measured on
*document-local, ~500-token* resolution over 20 edges and two models, and does **not** speak to harder
cross-document or long-context extraction (§6.6, §8).

![Fig. 4](figures/fig4_extraction.png)

*Figure 4. Implicit-reference extraction is tractable on a small document-local held-out set (n = 20). Two
frontier models resolve the held-out implicit cross-references where the heuristic cue-linker fails
completely — so the earlier 0/43 figure reflected a weak extractor, not an inherently hard task. We report
this as "tractable on this regime," not "solved": 20/20 gives a Wilson 95% lower bound of ≈ 84%, and the
result is document-local (~500 tokens) and does not extend to cross-document or long-context extraction.*

### 6.6 Cross-document scoping: a naive agent fails, a competent agent closes it

The strongest "structure is needed" *candidate* — and a cautionary tale about baselines. A clause defers, by
concept, to a rule defined in **another document** (a federation of rulebooks sharing a master code); the
answer to "penalty for tampering in rulebook R" lives in R's federation's master code, found only via a
*membership* relation, not similarity. Single-shot flat retrieval **fails completely** (0%). A **naive** ReAct
agent (one-line actions, 60-token budget, no planning, no clause identifiers) reaches only **35%**, confidently
citing the *wrong* federation. It is tempting to call this a capability gap — and an earlier draft of this
paper did. **It is not**, and our own fair-baseline protocol catches the error: a **competently-engineered**
agent — ReAct with a reasoning scratchpad, an explicit "find the governing code, then read its rule"
decomposition, clause identifiers in the snippets, and up to eight searches — reaches **98% [97–100]** across
three seeds (Figure 5), matching the structured graph. (That structured graph *extracts* the membership
relation from the roster text, not from gold edges, and reaches 100%; the gold-edge version is a labeled
ceiling.) The structured graph's advantage is therefore **not capability but cost**: ~3 query-time LLM calls
for the agent versus **zero** for the index, plus determinism and exact provenance. We report the naive
number precisely because the 35%→98% jump under a fair agent is the clearest illustration of *why* "structure
is necessary" claims demand strong baselines — the benchmark's central methodological point, applied here to
our own work.

![Fig. 5](figures/fig5_crossdoc.png)

*Figure 5. Cross-document scoping. Single-shot flat retrieval cannot reach the answer; a naive ReAct agent
reaches only 35% (wrong-federation errors); but a competently-scaffolded agent reaches 98% (3 seeds), matching
the structured graph that extracts membership from roster text. The gap was an agent-engineering artifact, not
a capability deficit. Synthetic federation construction, 3 seeds, n=40 each.*

### 6.7 Synthesis

Figure 6 summarizes the settings. Naive single-shot retrieval (or a naive agent) fails wherever the answer
is not a retrievable passage — but in **every** case the strongest *fair* baseline matches the realistic
structured graph: a full-context model in-context, flat retrieval at a matched budget, route-then-retrieve
under scale, text-to-SQL on aggregates, a frontier model for extraction, and a competently-engineered agent
for cross-document scoping. Each apparent "structure wins" result reduced, under a fair baseline, to no
capability gap. The one residual we initially believed survived — within-document `cross_ref` (Table 1) —
should be read with the same caution: it is measured against single-shot routed retrieval, and a stronger
reader/agent may close it too; we report it but do not lean on it.

![Fig. 6](figures/fig6_synthesis.png)

*Figure 6. The central result. Across every setting the strongest fair baseline performs on par with the
realistic structured graph; structure adds no new capability. Its advantages are efficiency (zero query-time
LLM calls), determinism, and verifiable provenance.*

| setting | naive single-shot / agent | strongest fair baseline | structured graph | capability gap |
|---|---|---|---|---|
| in-context (fits window) | — | full-context model (solves) | solves | none |
| retrieval @ matched k | ties | flat retrieval @5 (ties L1; L2 equivalent within ±10%, small structured edge) | ties | none |
| scale | appears to win | route-then-retrieve (ties) | ties | routing artifact |
| corpus aggregate | **fails** | text-to-SQL / cache-agent (solve) | solves | none (known index) |
| implicit extraction (doc-local) | heuristic 0/20 | frontier model (100%, 2 models) | solves | none |
| within-doc `cross_ref` | low | routed flat (75% / acc 60%) | 97% / acc 90% | residual; may also be baseline-limited |
| cross-document scoping | **0% / naive agent 35%** | **competent agent (98%, 3 seeds)** | 100% | **none (agent-engineering artifact)** |

### 6.8 Headroom on demand: the instrument still discriminates

A fair concern follows from §6.1–6.7: if competent fair baselines reach 90–100% on the standard settings,
does the benchmark have room left to measure *future* "structure helps" claims? Yes — because the
generator's difficulty is **parametric**. We exercise one such dial: **exact aggregation at scale**. We give
a reader *all* the records in context (so there is no retrieval bottleneck — any failure is pure
aggregation) and ask for an exact sum or threshold-count over `N` records. A structured index is exact by
construction; the question is whether a frontier reader stays at ceiling. It does not (Figure 7): gpt-4o's
exact-sum accuracy falls from **100% at N=5 to 17% at N=20 to 0% at N≥40** (mean absolute error growing to
~98 at N=40 and ~209 at N=80), and exact counts are unreliable even at small `N`. The structured index stays at 100%.

We are careful about what this does and does not show. It demonstrates the instrument can be driven to
discriminate *systems* on demand — here, a text-*reader* (below ceiling) from any *programmatic* system
(exact). It does **not** restore headroom for this paper's central question — *does structure beat a fair
baseline?* — because text-to-SQL and a cache-agent, both already in our fair-baseline suite (§6.4), are also
exact here; the discriminator is programmatic computation, not structure. Indeed, across all six settings we
found **no** regime where structure separates from a competent fair baseline, and we do not claim §6.8
provides one. The honest headroom this instrument offers is for measuring *system quality* (text-reading vs.
programmatic aggregation, retrieval recall, version routing) — not for resurrecting a structure-capability
claim, which our results uniformly do not support. Because this collapse is *context-invariant* (the records
are given in the prompt, so a larger window cannot help), we promote exact aggregation from a one-off
headroom demonstration to a first-class **ranked hard track** (§7.2), alongside near-duplicate version
disambiguation and deep temporal multi-hop — the tracks on which the leaderboard stays discriminative as
models and context windows scale.

![Fig. 7](figures/fig7_headroom.png)

*Figure 7. Headroom on demand. Given all records in context, a fair LLM reader's exact-aggregation accuracy
collapses from 100% to 0% as the number of records grows, while a structured index is exact. The standard
settings are near-saturated by design of the comparison, but the generator's parametric difficulty restores
discriminative power on demand.*

### 6.9 Results at a glance

Table 2 compares the systems. The key message is in the *properties*, not the accuracy: on the standard
settings **answer accuracy is comparable across the fair systems** (§6.7; e.g. L2 multi-hop: flat-RAG 60% vs
text-induced graph 66%), so the columns that actually separate them are **cost, determinism, provenance, and
robustness**, not capability. All numbers are measured (query-time LLM-call counts are a cost/latency proxy;
accuracy columns are from §6).

*Table 2. Systems × properties. ✓/✗ qualitative; numbers measured. "Query-time LLM calls" excludes any
one-time, offline index build. The structured systems show **0** query-time LLM calls because, in our
implementation, the question is compiled to a database/graph query by a **deterministic rule-based parser**
(it reads the version selector and question category from the query text and fills a fixed query template) —
no model writes the query. This makes the **0-call / deterministic** property *conditional on canonical
phrasing*: a rule-based query parser is brittle to paraphrase by construction, so a conventional LLM-driven
text-to-SQL planner would instead cost ~1 query-time call, buying phrasing-robustness the rule-based parser
lacks. Quantifying that accuracy-under-paraphrase trade for these systems is a deferred experiment; we do not
claim the deterministic parser is robust, only that it is exact and cost-free on canonical queries.
"Agg.@scale" = exact-sum accuracy at N=40 records; it measures **programmatic computation vs. LLM arithmetic**
(text-to-SQL and the graph both reduce to an exact index/aggregate), **not** a structure-specific capability —
any programmatic system scores 100% here, and we do not read this column as evidence for structure.*

| system | auditable provenance | deterministic | query-time LLM calls | needs a built index | robust to corpus > context window | cross-doc acc | agg.@scale |
|---|---|---|---|---|---|---|---|
| full-context LLM | ✗ (opaque) | ✗ | 1 | ✗ | ✗ (locked out) | n/a (locked out) | **0%** |
| flat-RAG @5 + reader | ~ (cites passages) | ✗ | 1 (+ embed) | ✗ | ✓ | 0% | ✗ |
| route-then-retrieve + reader | ~ (cites passages) | ✗ | 1 (+ embed) | ✗ (needs a router) | ✓ | — | ✗ |
| agentic RAG (strong ReAct) | ~ (reasoning trace) | ✗ | **≈3.2** (2.2 searches + answer) | ✗ | ✓ | **98%** | ✗ (LLM arithmetic) |
| text-to-SQL / structured index | ✓ (query + exact provenance) | ✓ | **0** | ✓ (schema) | ✓ | 100% | **100%** |
| graph index (edges induced from text) | ✓ (typed edges + provenance) | ✓ | **0** | ✓ (edges) | ✓ | 100% | **100%** |

The table makes the paper's thesis concrete: a competent agent *matches* the structured systems on accuracy
(98% vs 100% cross-document) but at **≈3 LLM calls per query, non-deterministically, with only a reasoning
trace for provenance**; the structured systems answer at **zero query-time model cost, deterministically,
with exact provenance** — and stay exact where the LLM reader collapses (aggregation at scale). That trade —
*not* a capability gap — is structure's actual value proposition.

**Against our fair baselines, our structured index adds no capability they lack.** On every setting we
tested, once the baseline is made fair — a matched retrieval budget, document routing, query reformulation,
an agent that can actually plan — it matches our text-induced structured graph at both recall and answer
accuracy. The hard cases where naive methods fail (corpus aggregates, cross-document scoping) are recovered
by a *known* fair method (an index, or a competently-scaffolded agent), not by structure uniquely. In every
instance we examined, an apparent "structure is necessary" result was an artifact of a weak comparison. We
state the claim at this scope deliberately: it covers our fair baselines, the structured index *we* build,
and the two published systems we run natively — HippoRAG and the VersionRAG prototype (§6.2, §8); GraphRAG
we do not run natively (version-blind, so expected to mirror HippoRAG; §8). The contribution is the
instrument and the fair-baseline map, not a refutation of every published system.

**Why structure is still worth building.** Equal accuracy is not equal cost or equal trust. A structured
temporal index answers *deterministically, with exact and auditable provenance, at zero query-time model
cost* — versus the several reasoning-and-retrieval LLM calls a competent agent needs per query. When a wrong
penalty value is unacceptable and "the model reasoned its way there" is not an acceptable audit trail, the
structured pipeline — extract each document's structure once, then run exact temporal queries over a
verifiable index — is the appropriate *system*, even though it is not a new *capability*.

**Why the instrument, and the negative result, are useful.** We do *not* claim to have surveyed the graph-RAG
literature or shown that specific published systems used weak baselines. What is established is narrower and
well-cited: in multi-hop QA, apparent reasoning gains frequently reflect weak baselines rather than genuine
capability (Min et al., 2019; Trivedi et al., 2020; Chen and Durrett, 2019). We show the same hazard arises
for "structure helps" claims in temporal/versioned retrieval — on our *own* three structure claims, each of
which dissolved under a strengthened baseline (§6.2, §6.3, §6.6), and against a published graph-RAG that
matches dense retrieval at full scale (HippoRAG, §6.2) — and we provide a contamination-free instrument and a
fair-baseline protocol so others can test such claims on their own systems. That the protocol overturned our
own headline (a naive agent's 35% became 98% under a competent one) is exactly what such an instrument is
for. A well-controlled "structure did not add capability here, and here is exactly why" — reproducible and
generalizing beyond our experiments — is itself the contribution.

---

## 7. Design principles: a saturation-resistant leaderboard

A benchmark whose corpus fits a context window has a built-in expiry date: a full-context reader
saturates it (§6.1), and any future model — or simply a larger context window — can "win" without doing
the temporal/versioned reasoning the benchmark is meant to measure. This is the central design threat for
VERA-Bench, and we address it not by fiat but by construction. The wrong fix is an **arbitrary context
cap** ("submissions may use at most *W* tokens"): it is unenforceable on a public leaderboard, arbitrary in
its threshold, and obsolete on the next model release (context windows grew from ~4K to >1M tokens in two
years). Instead we make *difficulty a controlled parameter*, so that "use a bigger window" becomes the axis
we measure rather than a loophole. Four principles follow; together they let the same generator drive a
leaderboard that stays discriminative as models scale. The online submission server that operationalizes
principle 4 is engineering we defer to a subsequent release; the design below is what it evaluates.

### 7.1 Parametric corpus scaling and *effective corpus size*

Because a corpus instance is generated, corpus length is a free parameter. We release **scale tiers** —
**S** (fits an 8K window), **M** (128K), **L** (~1M), **XL** (beyond any current window, ≥10M tokens) —
produced by pooling and padding generated rulebooks around the same event-sourced gold, so the *answer* is
unchanged while the *haystack* grows. A system is then characterized not by a single accuracy but by an
**accuracy-vs-corpus-size curve**, summarized by its **effective corpus size**: the largest tier at which
it stays above a fair short-context baseline (a MiniLM retriever + reader at budget *k*). This is the
long-context community's standard answer to exactly this saturation problem — RULER's *effective context
length* (Hsieh et al., 2024), and the length-controlled evaluations of ∞Bench (Zhang et al., 2024),
LongBench (Bai et al., 2024), and HELMET (Yen et al., 2025). A full-context reader has a *finite* effective
corpus size (it degrades, then is locked out when the corpus exceeds its window; Table 2); a structured
index's curve is flat by construction. The crossover between "context suffices" and "computation required"
is the measurement, and it moves right — but never to infinity — as windows grow.

The *deterministic* half of this curve is measured (Figure 8; three tiers S/M/L, three seeds, corpus grown
from ~8K to ~902K tokens with distractor rulebooks around a fixed gold; numbers reconcile to the released
`sat_scale_tiers` artifact). The structured index stays exact (**100%** at every tier) at **zero** query-time
model cost; flat retrieval at *k*=5 declines from **94% → 81% → 74%** (S→M→L) at a near-constant ~150-token
query-time cost; and the **full-context** system's query-time cost is the corpus itself (≈8K → 111K → 902K
tokens), *locked out* entirely once the corpus exceeds the window. So a larger context window is the axis
being **priced**, not a free win: it costs orders of magnitude more and, past the window, cannot run at all.
The full-context reader's *accuracy* line is now **measured** (Qwen3-235B-Instruct, served window 160K, same
seeds/pools as the deterministic lines): it degrades from **81% (S, ~8K tokens) → 40% (M, ~111K)** and is
**locked out at L (~902K)** — the "lost in the middle" effect (Liu et al., 2024) made concrete, and at M the
*k*=5 retriever (81%) already **beats** the full-context reader (40%). Its **effective corpus size is ~7.6K
tokens** (the largest tier above the τ=0.5 floor) against ~902K for structure and retrieval — a ≈120× gap.
A larger context window is therefore not merely costlier: past a modest size it is also *less accurate* than
bounded retrieval, and eventually cannot run. One honest caveat remains: the haystack is built from
*topically-unrelated* distractor rulebooks (disjoint vocabulary), so this measures robustness to *unrelated*
padding; the harder regime — same-family, vocabulary-overlapping distractors and near-duplicate versions of
the focus clause — is the version-disambiguation stressor of §7.2, and effective-corpus-size under
*confusable* padding is the stronger test we flag as the next measurement.

![Fig. 8](figures/fig8_scale.png)

*Figure 8. Scale tiers and effective corpus size. (a) Accuracy vs corpus size: the structured index is
scale-invariant (exact, 100%) and fixed-budget flat retrieval is near-flat (94→81→74%), while the
full-context reader **degrades 81→40%** from ~8K to ~111K tokens and is **locked out** at ~902K — its
effective corpus size (~7.6K) is ~120× smaller than structure/retrieval (~902K). (b) Query-time input cost:
the structured index is zero and flat retrieval is ~constant, while the full-context reader must ingest the
entire corpus — growing without bound and locked out past the window. "Bigger context window" is the measured
axis, not a loophole — and past a modest size it is also less accurate than bounded retrieval.*

### 7.2 Context-invariant hard tracks

The tiers above stress *retrieval* under length. Orthogonally, we rank systems on tracks whose difficulty is
**independent of whether the corpus fits in context** — where the bottleneck is computation or
disambiguation, not access, so a larger window cannot help. Three, all already supported by the generator:

- **Exact aggregation at scale (§6.8).** The records are *given* in context, yet a frontier reader's
  exact-sum accuracy collapses 100%→0% as record count grows, while any programmatic system is exact. We
  promote this from a headroom demonstration to a **ranked track**.
- **Near-duplicate version disambiguation.** We scale the number of near-identical clause-versions in
  context; the correct edition is a *reasoning needle* that shares almost all surface form with its
  distractors, so more context means *more confusable versions*, not an easier task — the version-analogue
  of no-lexical-overlap needle retrieval (NoLiMa; Modarressi et al., 2025) and latent-structure queries
  (Michelangelo; Vodrahalli et al., 2024).
- **Deep temporal multi-hop.** Reference-chain depth is a parameter (currently 2–3); extending it forces
  the system to carry version state across many hops, which long-context reading does poorly even when every
  hop is present (Liu et al., 2024).

These tracks are where a genuine "structure helps" (or "better reasoning helps") claim could still separate
systems; our fair-baseline protocol (§5) applies to them unchanged.

### 7.3 A multi-axis (Pareto) leaderboard

Equal accuracy is not equal system quality — the load-bearing message of §6.9. A single-accuracy leaderboard
invites "just use a 2M-token window"; a multi-axis one prices that choice correctly. We rank on the
**Pareto frontier** of:

| axis | what it captures | why a large window is penalized |
|---|---|---|
| answer accuracy | correctness under the audited scorer | table stakes |
| **cost** (tokens, \$, per query) | query-time compute | a full-context call at tier L/XL is orders of magnitude more expensive than an index lookup |
| **latency** | wall-clock per query | full-context at scale is slow; an index is O(lookup) |
| **provenance correctness** | did it cite the exact clause+version used? (§7.4) | an opaque reader that answers right but cannot cite loses this axis |
| **determinism** | pass/fail reproducibility across seeds | a sampled reader is non-deterministic; an index is exact |

This is holistic, multi-metric evaluation in the sense of HELM (Liang et al., 2023), specialized to the
retrieval-vs-computation trade-off this paper is about. It is also the only framing under which our negative
result is *actionable*: structure and a competent agent tie on accuracy but sit at opposite corners of the
cost/determinism/provenance frontier (Table 2), and the leaderboard makes that visible instead of hiding it
behind a single number.

### 7.4 A living, regenerable leaderboard (contamination- and overfit-resistant)

A static test set decays: once public, it leaks into training data and is overfit by leaderboard climbers
(Golchin and Surdeanu, 2024; Jacovi et al., 2023). A parametric, contamination-free generator is the
standard remedy — the design behind LiveBench (White et al., 2025) and LiveCodeBench (Jain et al., 2025),
and the dynamic-benchmarking argument of Dynabench (Kiela et al., 2021). We exploit it directly: the public
release is a **development** split, while the **leaderboard test is a hidden, periodically-regenerated seed**
(new games, same schema and gold procedure — "new unseen games = new seed"). Because gold is a pure function
of the event log (§4.3), regeneration is free and correctness is guaranteed, so the leaderboard can refresh
on a fixed cadence without a re-annotation cost. Submissions are evaluated server-side against the current
hidden seed; overfitting to a leaked test set yields no durable rank.

### 7.5 Divisions, not caps

Finally, where a controlled comparison *wants* a budget constraint (e.g. "which system is best under a fixed
token budget?"), we express it as an **optional division** — a *constrained-budget* track reported
**alongside** the unconstrained one, never instead of it — mirroring open/closed divisions in systems
benchmarks. This gives the community a principled budget-controlled comparison without imposing an arbitrary
global cap, and keeps the headline leaderboard honest about what unconstrained frontier systems actually do.

Together, §7.1–7.5 convert the "the corpus is small, so a bigger window wins" objection into the
instrument's organizing principle: difficulty is a dial, cost and provenance are first-class, and the test
set never stops moving.

---

## 8. Limitations

- **Specialist coverage is partial (scope of the negative result).** We evaluate our own structured systems
  (a graph with typed edges *induced from the clause text*, a curated-edge ceiling, and a text-to-SQL index)
  **plus a published graph-RAG and a version-aware prototype, run natively** (§6.2): **HippoRAG** (Gutiérrez
  et al., 2024) at full scale (all 36 games, 6 retrieval categories), which matches dense retrieval; and
  **VersionRAG**, a publicly-available version-*aware* *prototype* (a bachelor's-thesis implementation, not a
  peer-reviewed system), across the same 36 games / 6 categories (n = 300), which returns the correct
  point-in-time answer 53% of the time vs the structured index's 100%. Two caveats bound the VersionRAG probe:
  it is a research prototype, and its retrieval-recall score partly reflects its query-router not firing
  version-selection on our *natural date phrasings*. We addressed the natural follow-up by running VersionRAG's
  **full native pipeline at the answer level** (its generator reconstructs the point-in-time text from the
  change log — its intended, version-aware use) on a 9-game subset (n = 75): it reaches only **26%**, no higher
  than its retrieval recall there, so the gap is *not* merely a router artifact — its version-awareness is
  reconstruction-based and lossy, not exact selection (§6.2). We report it as prototype behavior, not a claim
  about every version-aware system. We also do **not** run
  **GraphRAG** (Edge et al., 2024) natively (version-blind, so expected to mirror HippoRAG). Our claim is
  therefore *against our fair baselines, HippoRAG, and VersionRAG, structure adds no retrieval capability
  those baselines lack* — not a refutation of every published system.
- **Diagnostic, not deployment.** We frame VERA-Bench as a *controlled diagnostic instrument*: synthetic by
  design (the only way to guarantee contamination-freeness and to dial difficulty parametrically), with a
  **real-law anchor of 141 questions across five UK statutes** (Computer Misuse Act 1990, Misuse of Drugs Act
  1971, Theft Act 1968, Road Traffic Act 1988, Proceeds of Crime Act 2002), built from official point-in-time
  legislation (legislation.gov.uk, Open Government Licence). Crucially, our deterministic engine **reproduces
  the official as-held text at every version boundary (83/83) and at 116/123 intermediate probe dates the log
  was not built from** — evidence the same event-sourced methodology transfers to real amended law. We still
  make no *deployment* claim about real legal QA (that would need practitioner-validated questions and
  multi-jurisdiction coverage), but external validity is now grounded in real, verifiable, multi-statute data
  rather than a single statute. The cross-document setting remains a synthetic federation construction
  (3 seeds, n=40).
- **L2 subset (Table 1) — since extended.** The Table 1 end-to-end numbers are on a 10-game subset with one
  reader (gpt-4o) and wide confidence intervals. The larger multi-reader follow-up has been run: the
  full-36-game, two-reader (Qwen3-235B-Instruct, deepseek-chat) TOST study (§6.2) shows fair flat@5 and the
  structured index are equivalent within the ±10% margin, with a small but statistically significant
  structured edge (+3.9 points pooled) confined to the reference-following categories. The within-document
  `cross_ref` residual should still be re-examined against a stronger reader or an agentic retriever before
  being relied on.
- **Extraction scope.** The "extraction is tractable" result is document-local (~500 tokens), two models, 20
  held-out edges (Wilson 95% LB ≈ 84%); it does *not* extend to cross-document or long-context extraction, and
  we do not call it "solved."
- **Efficiency not yet a full cost study.** We report query-time LLM-call counts (≈ 3 for the agent — about
  2.2 searches plus one answer call — vs zero
  for the index); a full multi-seed cost/latency curve at scale is the natural next experiment, since
  efficiency — not capability — is structure's load-bearing advantage.
- **Scorer scope.** The value-accept path is anchored to small number-words; large-count and arithmetic value
  questions are out of scope by design. Separately (§4.4), the scorer is robust to paraphrase and to
  wrong-version substitution — verified per item — but **not adversarially robust**: version-hedging (an
  answer concatenating several versions of the target clause) and value-enumeration answers pass under the
  current length cap, and repeal items are negation-blind (a denial that contains a repeal-marker keyword —
  "never removed" — passes). No evaluated system emits such answers, so no number reported in this paper is
  affected; but before the hidden-seed leaderboard (§7.4) accepts external submissions, the scorer needs
  negative checks (reject an answer that also matches another version's accept spec; reject repeal-marker
  matches inside a negated frame; tighten the cap for value items).

---

## 9. Conclusion

We introduced VERA-Bench, a contamination-free, deterministic benchmark for temporal versioned-rule question
answering, and used it to test — adversarially and across six settings — whether structure provides a
capability that fair baselines lack. The answer is **no**: on every setting, once the baseline is made fair
(a matched budget, document routing, an index for aggregates, an agent that can actually plan), it matches
the structured graph at both recall and answer accuracy. Each apparent "structure wins" result — including
one our *own* first drafts asserted, where a naive agent's 35% on cross-document scoping became 98% under a
competent agent — dissolved under a stronger baseline. Structure's real value is therefore not capability but
**efficiency** (zero query-time model calls), **determinism**, and **verifiable provenance** — which matter
for high-stakes settings. We release the benchmark and the fair-baseline protocol so that "structure helps"
claims can be measured honestly, on an instrument designed to make weak baselines impossible to hide behind.

*Code, data, and figure-generation scripts are released with the benchmark.*

---

## References

*BibTeX for all entries is provided in `references.bib`.*

- Bai, Y., Lv, X., Zhang, J., et al. (2024). LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding. *ACL*.
- Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., & Zhang, C. (2023). Quantifying Memorization Across Neural Language Models. *ICLR*.
- Chen, J., & Durrett, G. (2019). Understanding Dataset Design Choices for Multi-hop Reasoning. *NAACL*.
- Chen, W., Wang, X., & Wang, W. Y. (2021). A Dataset for Answering Time-Sensitive Questions. *NeurIPS Datasets & Benchmarks*.
- Clark, P., Tafjord, O., & Richardson, K. (2020). Transformers as Soft Reasoners over Language. *IJCAI*.
- Dhingra, B., Cole, J. R., Eisenschlos, J. M., Gillick, D., Eisenstein, J., & Cohen, W. W. (2022). Time-Aware Language Models as Temporal Knowledge Bases. *TACL*.
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J. (2024). From Local to Global: A Graph RAG Approach to Query-Focused Summarization. *arXiv:2404.16130*.
- Gao, L., Ma, X., Lin, J., & Callan, J. (2023). Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE). *ACL*.
- Golchin, S., & Surdeanu, M. (2024). Time Travel in LLMs: Tracing Data Contamination in Large Language Models. *ICLR*.
- Guha, N., Nyarko, J., Ho, D. E., Ré, C., et al. (2023). LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in LLMs. *NeurIPS Datasets & Benchmarks*.
- Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y. (2024). HippoRAG: Neurobiologically Inspired Long-Term Memory for LLMs. *NeurIPS*.
- Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review. *NeurIPS Datasets & Benchmarks*.
- Ho, X., Nguyen, A.-K. D., Sugawara, S., & Aizawa, A. (2020). Constructing a Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps (2WikiMultiHopQA). *COLING*.
- Huwiler, D. VersionRAG: Versioned Document Retrieval-Augmented Generation. *Prototype implementation (bachelor's thesis)*, github.com/danielhuwiler/versionrag.
- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., & Ginsburg, B. (2024). RULER: What's the Real Context Size of Your Long-Context Language Models? *COLM*.
- Jacovi, A., Caciularu, A., Goldman, O., & Goldberg, Y. (2023). Stop Uploading Test Data in Plain Text. *EMNLP*.
- Jain, N., Han, K., Gu, A., et al. (2025). LiveCodeBench: Holistic and Contamination-Free Evaluation of LLMs for Code. *ICLR*.
- Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *EMNLP*.
- Kiela, D., Bartolo, M., Nie, Y., et al. (2021). Dynabench: Rethinking Benchmarking in NLP. *NAACL*.
- Koreeda, Y., & Manning, C. D. (2021). ContractNLI: Document-level NLI for Contracts. *Findings of EMNLP*.
- Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*.
- Li, J., Hui, B., Qu, G., et al. (2023). Can LLM Already Serve as a Database Interface? (BIRD). *NeurIPS Datasets & Benchmarks*.
- Liang, P., Bommasani, R., Lee, T., et al. (2023). Holistic Evaluation of Language Models (HELM). *TMLR*.
- Liška, A., Kočiský, T., Gribovskaya, E., et al. (2022). StreamingQA: A Benchmark for Adaptation to New Knowledge over Time in QA Models. *ICML*.
- Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the Middle: How Language Models Use Long Contexts. *TACL*.
- Magar, I., & Schwartz, R. (2022). Data Contamination: From Memorization to Exploitation. *ACL*.
- Min, S., Wallace, E., Singh, S., Gardner, M., Hajishirzi, H., & Zettlemoyer, L. (2019). Compositional Questions Do Not Necessitate Multi-hop Reasoning. *ACL*.
- Modarressi, A., Deilamsalehy, H., Dernoncourt, F., Bui, T., Rossi, R. A., Yoon, S., & Schütze, H. (2025). NoLiMa: Long-Context Evaluation Beyond Literal Matching. *ICML*.
- Petroni, F., Piktus, A., Fan, A., Lewis, P., et al. (2021). KILT: A Benchmark for Knowledge Intensive Language Tasks. *NAACL*.
- Pipitone, N., & Alami, G. H. (2024). LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain. *arXiv:2408.10343*.
- Press, O., Zhang, M., Min, S., Schmidt, L., Smith, N. A., & Lewis, M. (2023). Measuring and Narrowing the Compositionality Gap in Language Models (Self-Ask). *Findings of EMNLP*.
- Rajpurkar, P., Zhang, J., Lopyrev, K., & Liang, P. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text. *EMNLP*.
- Saxena, A., Chakrabarti, S., & Talukdar, P. (2021). Question Answering over Temporal Knowledge Graphs (CronKGQA). *ACL*.
- Sinha, K., Sodhani, S., Dong, J., Pineau, J., & Hamilton, W. L. (2019). CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text. *EMNLP*.
- Tafjord, O., Dalvi, B., & Clark, P. (2021). ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language. *Findings of ACL-IJCNLP*.
- Trivedi, H., Balasubramanian, N., Khot, T., & Sabharwal, A. (2020). Is Multihop QA in DiRe Condition? *EMNLP*.
- Trivedi, H., Balasubramanian, N., Khot, T., & Sabharwal, A. (2022). MuSiQue: Multihop Questions via Single-hop Question Composition. *TACL*.
- Trivedi, H., Balasubramanian, N., Khot, T., & Sabharwal, A. (2023). Interleaving Retrieval with Chain-of-Thought Reasoning (IRCoT). *ACL*.
- Vodrahalli, K., Ontañón, S., Tripuraneni, N., et al. (2024). Michelangelo: Long Context Evaluations Beyond Haystacks via Latent Structure Queries. *arXiv:2409.12640*.
- Weston, J., Bordes, A., Chopra, S., Rush, A. M., et al. (2015). Towards AI-Complete Question Answering: A Set of Prerequisite Toy Tasks (bAbI). *arXiv:1502.05698*.
- White, C., Dooley, S., Roberts, M., et al. (2025). LiveBench: A Challenging, Contamination-Free LLM Benchmark. *ICLR*.
- Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., & Manning, C. D. (2018). HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. *EMNLP*.
- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *ICLR*.
- Yen, H., Gao, T., Hou, M., et al. (2025). HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly. *ICLR*.
- Yu, T., Zhang, R., Yang, K., Yasunaga, M., et al. (2018). Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL. *EMNLP*.
- Zhang, M. J. Q., & Choi, E. (2021). SituatedQA: Incorporating Extra-Linguistic Contexts into QA. *EMNLP*.
- Zhang, X., Chen, Y., Hu, S., et al. (2024). ∞Bench: Extending Long Context Evaluation Beyond 100K Tokens. *ACL*.
- Zhao, J., Zhang, R., Liu, L., Yang, H., Cai, X., & Su, X. (2026). LoHoSearch: Benchmarking Long-Horizon Search Agents Beyond the Human Difficulty Ceiling. *arXiv:2606.12837*.
- Zheng, L., Chiang, W., Sheng, Y., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS Datasets & Benchmarks*.

---

## Appendix A. Worked example per category

For every category the scorer satisfies: gold passes, an independent paraphrase passes, a wrong answer fails.
Example (`as_of_multi`): query *"…in force in 2036?"* → gold *"…each stacked kiln is worth four points…"* →
accept = value variants {"4 point", "four point"} → a paraphrase ("valued at four points") passes; a wrong
answer fails. The full per-category set is reproducible from the generator.

## Appendix B. Cross-reference resolution examples (held-out implicit, §6.5)

```
"…the consequences are those these rules set for a breach"      → model: §2.1.2  ✓   (cue-linker: —)
"…the breach provisions of this code apply to them"             → model: §1.1.4  ✓   (cue-linker: —)
"…brings the offender within the rules' treatment of a breach"  → model: §1.1.2  ✓   (cue-linker: —)
```
The heuristic cue-linker resolves none of these held-out phrasings; the model resolves all.
