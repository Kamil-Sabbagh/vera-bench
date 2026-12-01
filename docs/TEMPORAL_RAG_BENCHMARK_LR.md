# Literature Review — Benchmarks for Temporal / Versioned Graph-RAG (2024–2026)

**Purpose.** Find *external* benchmarks to validate the two claims of TAPIR / SAT-Graph-RAG
(temporal, hierarchical, deterministic Graph-RAG over Russian construction standards / СП norms
with amendments):

1. **Retrieval quality** — does it retrieve the correct clause / passage / span?
2. **Temporal / version validity** — does it return the edition valid at a given time, or how a clause changed?

**Method.** 8 parallel research agents, each on a distinct angle, using live web search + fetch
(arXiv / ACL Anthology / GitHub / HuggingFace / paperswithcode). The three most decision-critical
"closest comparator" claims were then adversarially verified against the source abstracts (status
flags below). Reflects the field as of **June 2026**.

> **Verification flags:** ✅ = confirmed against source · ⚠️ = paper real but some sub-claims
> unconfirmed (verify against full PDF) · ◻️ = single-agent claim, not independently re-checked.

---

## 0. Headline finding (the strategic one)

**No public benchmark combines all three of our dimensions at once:** (a) construction / engineering
*regulatory* text, (b) *Russian* language, (c) *amendment / version-aware* QA. Each pair exists in
isolation; the triple does not. This is corroborated independently by multiple agents and is itself a
**publishable contribution** — we can legitimately claim the first amendment-aware retrieval benchmark
for construction standards (and the first in Russian).

The closest peers that *do* exist bound the claim:
- **VersionQA / VersionRAG** ✅ — confirms "versioned-document QA" is a real, named task (but software docs, 100 Q).
- **"Can LLMs Time Travel?"** ✅ — confirms the legal + amendment-period setting is being worked on (but Chinese law, agentic-search framing).
- **de Martim, JURIX 2025** (our own architecture lineage, arXiv 2505.00039 — the `An Ontology-Driven Graph RAG for Legal Norms` PDF in this repo) proposed the *metrics* but instantiated **no quantitative benchmark** — it explicitly calls this "a notable gap." Our work fills that gap.

**Implication:** the two claims genuinely need **different datasets** (as you suspected). Use established
*retrieval* benchmarks to anchor claim (1), and a (mostly self-built, peer-method-comparable) *version-aware*
evaluation for claim (2), positioned against VersionQA + the legal-temporal peers.

---

## 1. RETRIEVAL-QUALITY track

### 1a. Legal / regulatory retrieval (closest in genre)

| Benchmark | Year/venue | Domain / lang | Size | Metric | Version-aware | Relevance | Notes |
|---|---|---|---|---|---|---|---|
| **LegalBench-RAG** ✅ | 2024, arXiv 2408.10343 | US contracts/policies (CUAD, MAUD, ContractNLI, PrivacyQA), EN | 6,858–6,889 Q / 714 docs | **char-span Precision@k, Recall@k** | No | **Primary (already used)** | Our existing external retrieval proof |
| **BSARD** ◻️ | ACL 2022 (Dutch ext. 2024) | Belgian statutes, FR(+NL) | 1,108 Q / 22,600 articles | Recall@k, MAP, MRP | No | **High** — statute-article retrieval, hierarchical corpus ≈ СП | BM25 R@100≈49%, dense≈80%, +graph≈82–84% |
| **MLEB** ◻️ | Oct 2025, arXiv 2510.19365 | Multi-juris legal incl. **regulatory guidance**, EN | 10 datasets | **NDCG@10** | No | **High** — newest, has a regulatory sub-track | 21 embedding models ranked; regulatory sub-score reported |
| **COLIEE Task 3** ◻️ | annual 2024–25 | Japanese Civil Code, JA/EN | 768 articles / ~1.1k Q | F2, P, R | No | Med-High — statute retrieval under exam queries | recall-weighted F2 fits compliance |
| **Housing Statute QA / Bar Exam QA** ◻️ | 2025, arXiv 2505.03970 | US statutes/case-law, EN | 6,853 + ~2,000 Q / up to 2M passages | Recall@10 | partial (multi-jurisdiction) | **High** — passage-level statute retrieval, large; low BM25 baseline mirrors our hard case | RegLab Stanford |
| **RegNLP / ObliQA (RIRAG)** ◻️ | 2024, arXiv 2409.05677 | Abu Dhabi financial reg, EN | 27,869 Q / 40 docs | RePASs | No | Med — regulatory retrieval+gen template | shared task |

### 1b. Graph-RAG retrieval protocol datasets (for apples-to-apples vs HippoRAG/KAG/etc.)

Standard multi-hop sets reported with **Recall@2 / Recall@5** (and EM/F1 for answers): **HotpotQA**,
**2WikiMultiHopQA**, **MuSiQue**, plus **MultiHop-RAG** (COLM 2024) whose **22% "temporal" query type**
is directly relevant. We can't run these on the СП corpus (wrong language/domain), but mirroring their
*exact protocol* on our own questions makes our retrieval numbers comparable to the graph-RAG literature.
Newer graph-RAG-specific suites: **GraphRAG-Bench** (2506.02404, ICLR 26), **WildGraphBench** (2602.02053).

⚠️ **Methodology caveat (well-corroborated):** LLM-as-judge "win-rate" metrics used by GraphRAG/LightRAG
are heavily biased (position/length/trial) — arXiv 2506.06331 showed LightRAG's 66.7% win-rate collapsed
to 39.1% debiased. Prefer EM/F1/Recall + deterministic ground truth; if using an LLM judge, debias and
pair it with a non-LLM metric.

### 1c. Russian / multilingual — to remove the *language* confound

Evaluating only on English LegalBench-RAG confounds language (EN vs RU) with domain (US-legal vs СП).
Same-language retrieval benchmarks isolate that:

| Benchmark | Russian? | Domain | Metric | Relevance |
|---|---|---|---|---|
| **ruMTEB** (2024, NAACL 25) | ✅ | news/Wiki (3 retrieval tasks) | NDCG@10 | **High** — plug our MiniLM in directly |
| **RusBEIR** (2025, arXiv 2504.12879) | ✅ | 17 datasets, multi-domain (no legal) | NDCG@10, MAP, Recall@10 | **High** — could contribute a СП subset as a new entry |
| **MIRACL — ru split** | ✅ | Wikipedia | NDCG@10, Recall@100 | High — standard cross-paper number |
| **RuTaR** (Dialogue 2025) | ✅ | **Russian tax-law RAG** | accuracy + retrieval | **Med-High** — the only Russian *legal RAG* benchmark found; closest design analog |
| **RusLawOD** (2024) | ✅ | 304k Russian federal laws (corpus, dated) | — (corpus) | Med — domain-adapt / future version work |
| **RuREBus** (2020) | ✅ | Russian gov/strategic docs | F1 (NER/RE) | Med — closest Russian regulatory genre |

> Multilingual legal suites (**MultiEURLEX, LEXTREME, MultiLegalPile, LegalLAMA**) all **exclude Russian** —
> a documented community gap that strengthens our motivation.

---

## 2. TEMPORAL / VERSION-VALIDITY track (the core novelty)

### 2a. Version-aware / amendment-aware (the bullseye)

| Benchmark | Year | What it tests | Domain | Size | Metric | Status | Relevance |
|---|---|---|---|---|---|---|---|
| **VersionQA (VersionRAG)** | Oct 2025, 2510.08109 | pick correct doc version; implicit change detection | software docs | 100 Q / 34 versioned docs | accuracy; impl.-change acc. | ✅ verified (90% vs 58% naive / 64% GraphRAG; 60% vs 0–10% on change) | **Very High** — only true versioned-doc QA benchmark; primary comparator |
| **"Can LLMs Time Travel?"** | May 2026, 2605.25920 | temporal consistency in legal agentic search; trained on multi-amendment-period data | legal (Chinese) | 13 legal tasks | beats SOTA 12.9–29.8% | ✅ paper verified; ⚠️ "16 statutes×13 versions / LAR / ROUGE-L" details **unconfirmed** | **High** — closest legal-temporal analog |
| **DIFFQG** | EACL 2023, 2303.00242 | generate Q whose answer differs between v1/v2 | news/web | 759 changed + 1,153 control | change-detection acc. | ◻️ | Med-High — inter-edition diff QA |
| **ViHERMES** | Feb 2026, 2602.07361 | multihop QA w/ **amendment tracing** | Vietnamese healthcare reg | n/a | QA+retrieval | ◻️ | Med — domain-adjacent + explicitly amendment-aware |

### 2b. Point-in-time / "as-of-date" QA (mostly Wikipedia/KG — for motivation + protocol)

| Benchmark | Year | Point-in-time | Change-over-time | RAG? | Relevance |
|---|---|---|---|---|---|
| **TimeQA** (hard split) | NeurIPS 2021 | **Yes** | No | Yes | High — query-window ≠ context-window = "amended mid-period" |
| **TempReason L2** | ACL 2023 | **Yes** | No | open-book | High |
| **MenatQA** (scope factor) | EMNLP 2023 | **Yes** | No | closed | High — probes exact "time window mismatch" failure |
| **SituatedQA** | EMNLP 2021 | **Yes** | No | Yes | High — 15-pt drop from stale retrieval = motivation |
| **CronQuestions** | ACL 2021 | **Yes** | partial | KG | High — (subj,rel,obj,[start,end]) ≅ versioned clause; Hits@1 |
| **MultiTQ** | ACL 2023 | **Yes** | No | KG | Med-High — day-level granularity; de-facto TKGQA primary |
| **TDBench** | Aug 2025, 2508.02045 | **Yes** | partial | TBD | ✅ verified: temporal-DB QA + **"time accuracy" metric**; ⚠️ "legal subset" **NOT** confirmed |
| **StreamingQA / ComplexTempQA / TemporalWiki / ArchivalQA** | 2022–24 | partial | some | mixed | Med/Low — streaming/historical, not versioned editions |

### 2c. Outdated-vs-current & evolving-corpus (stake-setting)

**HoH** (2503.04800, 96k Q / 219k docs — outdated docs cause ≥20% acc drop), **EvolvingQA** (NAACL 24),
**EvoWiki**, **QA-under-Temporal-Conflict / Temporal Wiki** (2506.07270), **FreshQA**, **CLARK/ERASE**,
**GrowOVER**. Useful to motivate *why* edition-mixing hurts — but note our problem is subtler:
the correct answer may be an **older** edition (valid at project date), not merely "the latest."

### 2d. Temporal-RAG *systems* & their evaluation recipe (what reviewers expect)

Recent systems — **TempRALM, TempRetriever (WSDM 25), MRAG (EMNLP 25), TimeR4 (EMNLP 24), MemoTime,
STAR-RAG, TG-RAG, T-GRAG, EvoReasoner, PoK, Temp-R1, TA-RAG, Zep/Graphiti** — converge on a recipe:
- **Datasets:** MultiTQ + CronQuestions + TimeQuestions (if structured TKG); TimeQA + SituatedQA /
  TempRAGEval (if text-RAG); a self-built domain set (e.g. ECT-QA, VersionQA) when none exists.
- **Metrics:** Hits@1 (TKGQA); EM/F1 (text QA); NDCG@10 (retrieval); **Temporal Coverage@k /
  Temporal Precision@k** (TEMPO, 2601.09523); Version Accuracy (VersionRAG).
- **Baselines:** Naive/Dense RAG, a non-temporal GraphRAG, a temporal baseline (TS-Retriever / TempRetriever), and an oracle upper bound.
- **The decisive ablation:** remove the temporal edges (SUPERSEDES / valid-from / valid-to) and show
  the system **degrades to naive-RAG error rate on version-conflicting questions** (cf. TG-RAG Table VII,
  VersionRAG implicit-change result). This is the single most persuasive experiment for our claim.

**Surveys to cite:** "It's High Time" (2505.20243) — primary temporal IR/QA survey; "TKGQA Survey" (2406.14191).

---

## 3. Domain-adjacent (construction / standards) — context, not benchmarks

No reusable public retrieval/QA benchmark exists for construction norms. Closest:
- **CODE-ACCORD** (2403.02231) — England/Finland building regs, 862 sentences, NER/RE only.
- **BifrostRAG** (2507.13625) — OSHA construction safety, dual-graph multihop QA (P 92.8/R 85.5/F1 87.3); dataset unreleased.
- **Japan River/Sediment standards GraphRAG** (2603.13307) — single-language engineering standards, 100 Q, GraphRAG.
- **Kazakhstan СП РК study** (Frontiers 2025) — **Russian, construction, СП-format**; but contradiction-detection only, no benchmark.
- **Telco-DPR** (2410.19790) — 3GPP technical-standard retrieval, versioned releases, MRR/Top-k.
- Building-code QA on **NBCC** (2505.04666) and **Danish BR18** (143 Q) — retrieval/QA studies, datasets not released.

---

## 4. Recommended metric set for our paper

**Retrieval claim:** span-level **Recall@k / Precision@k** (LegalBench-RAG-compatible) · **NDCG@10**
(TEMPO/IR-compatible) · **MRR** · report per-sub-corpus. Add a **same-language** number (ruMTEB / MIRACL-ru / RusBEIR).

**Temporal claim:** **Version Accuracy** (VersionRAG) · **Temporal Coverage@k / Temporal Precision@k**
(TEMPO) · **Amendment-Attribution F1** (de Martim's Action-Attribution). Use **deterministic ground truth**
(correct version/clause id) — **not** an LLM judge, which hallucinates on version-specific content.

**Stats:** small hand-built benchmark → report **bootstrap (BCa) CIs**; don't claim significance for <3pp
without multi-seed averaging; report inter-annotator agreement (Cohen's κ).

---

## 5. What is directly downloadable & runnable now

| Resource | Where | Use |
|---|---|---|
| LegalBench-RAG | github.com/zeroentropy-ai/legalbenchrag | retrieval (already integrated) |
| VersionQA / VersionRAG | github.com/danielhuwiler/versionrag ◻️ | version-aware comparator |
| HoH | github.com/0russwest0/HoH | outdated-vs-current stress test |
| TEMPO | github.com/tempo-bench/Tempo (CC-BY) | temporal retrieval metrics |
| ObliQA / RIRAG | github.com/RegNLP/ObliQADataset | regulatory QA+retrieval |
| RusBEIR | github.com/kaengreg/rusBeIR | Russian retrieval (contribute СП subset) |
| MIRACL (ru) | HF: miracl/miracl | Russian retrieval baseline |
| BSARD | HF: maastrichtlawtech/bsard | statute-article retrieval |
| RuTaR | github.com/rutar-anonymous/RuTaR | Russian legal RAG analog |
| EvolvingQA | github.com/kimyuji/EvolvingQA_benchmark | evolving-knowledge QA |
| ConflictBank | github.com/zhaochen0110/conflictbank | temporal knowledge conflict |

---

## 5b. Reproducibility scorecard (can we download it and run OUR system on it?)

Verdict key: **GREEN** = data + harness + params + baselines all available, our method drops in.
**YELLOW** = runnable but needs nontrivial work (shim / judge API / infra). **RED** = not feasible
without re-implementing their system or the data/eval isn't released.

| Benchmark | Track | Verdict | Embedder (theirs) | Metric | Baseline bar | Can we drop in? | Main blocker |
|---|---|---|---|---|---|---|---|
| **LegalBench-RAG** | Retrieval | 🟢 **GREEN** | text-embedding-3-large | char-span P@k / R@k (code in repo) | RCTS best; MAUD hardest R@64≈28%, PrivacyQA easiest R@64≈84% | **Yes** — `RetrievalMethod` ABC, feed (file,span,score); **no API key for scoring** | Corpus on Dropbox (checksum it); RCTS chunk-size unstated |
| **SituatedQA** | Temporal QA | 🟢 **GREEN** | Contriever (+ via MRAG) | EM/F1, AR@k, ER@k | MRAG 61.1% AR@1 vs Contriever 54.7%; ~15pt stale-drop | **Yes** — native open-retrieval; in TempRAGEval/MRAG harness (EMNLP'25) | Wikipedia dump frozen Dec 2021 — match snapshot |
| **TimeQA** | Temporal QA | 🟢 **GREEN** | via MRAG harness | EM/F1, AR@k, ER@k | FiD ~46% / human ~87%; MRAG ~49% EM | **Yes** — via TempRAGEval wrapper (same harness as SituatedQA) | original is reading-comprehension; must use MRAG wrapper for retrieval |
| **HippoRAG harness** (HotpotQA/2Wiki/MuSiQue) | Retrieval (graph-RAG) | 🟡 **YELLOW**→green | ColBERTv2 (v1) / NV-Embed-v2 (v2) | Recall@2/@5, EM/F1 | beat NV-Embed-v2 69.7/76.5/94.5 R@5 (MuSiQue/2Wiki/HotpotQA) | ~30 lines glue; `RetrievalRecall` class is retriever-agnostic; 1000-Q sets + corpus ship in repo (MIT) | exact passage-string match; v1-vs-v2 baseline goalposts |
| **VersionQA / VersionRAG** | **Version-aware** (bullseye) | 🟡 **YELLOW** | text-embedding-3-small | accuracy (GPT-4.1 judge) | VersionRAG 90% vs naive 58% vs GraphRAG 64%; implicit-change 60% vs 0–10% | shim `BaseRetriever`/`BaseGenerator` (~1–2h); dataset (100 Q) + 34 docs in repo | **GPT-4.1 judge (paid) + judge typo bug**; Neo4j to re-run their baseline; tiny (100 Q); no license |
| **TEMPO** | Temporal retrieval | 🟡 **YELLOW** | 20 retrievers (E5/DiVeR/BM25…) | nDCG@10 (free) + **Temporal Coverage@k / Precision@k** (LLM-judge) | DiVeR 32.0 nDCG@10 / 71.4 TC@10 | register 1 function in `retrievers.py`; data on HF (CC-BY, 2.44GB); **law ≈38% of one split** | temporal metrics need LLM-judge (~17k+ calls); 1.65M-doc indexing (GPU) |
| **"Can LLMs Time Travel?" / LegalSearch-R1** | Legal temporal (version) | 🟡 **YELLOW** | FAISS+BM25+RRF (Chinese legal) | task-avg; **LAR = char ROUGE-L** | LegalSearch-R1 55.9 in-domain; LAR ROUGE-L 96.7 vs 63.3 | eval JSONL present → non-LAR tasks runnable; **LAR needs the Chinese statute corpus (not confirmed released)** | Chinese-only; LAR corpus rebuild (~1–2 wk); RL agent (8×H100) not needed for eval |
| **MLEB** | Retrieval (legal embed) | 🟡 **YELLOW** | 21 models; SOTA Voyage 3 Large 85.71 | NDCG@10 | Voyage 3 Large 85.71 overall / 91.5 regulatory (clean ref; Kanon 2 has COI) | harness is **bi-encoder-only** → our hierarchical scoring doesn't fit; **bypass harness, score NDCG@10 via pytrec_eval (~1 day)** | our chunk_cos+α·doc_cos can't express in their script |
| **HoH** | "outdated vs current" | 🔴 **RED** (for our claim) | BGE-M3 (+reranker) | Perfect%−Harmful% | Llama-70B 51.7% | no eval harness; 219k-doc corpus may be gated | **scores "prefer latest" → would PENALIZE correct historical answers** (inverted to our thesis) |
| **RegLab Housing / Bar Exam QA** | Retrieval (statute) | 🔴 **RED** | E5-large-v2, BM25 | Recall@10 | BM25 5% / E5 7% (Bar); 18–50% (Housing) | data on HF (CC-BY) but **no eval code**; per-jurisdiction sharding | 3–5 days re-implement; Barbri subset gated |
| **TempReason** | Temporal QA | 🟡 YELLOW | oracle Wikipedia page | EM/F1 | fine-tuned T5 87–89 F1 (unfavorable bar) | oracle-page context ≠ open-retrieval → non-comparable | high fine-tuned bar; no RAG harness |
| **MenatQA** | Temporal QA | 🔴 RED | — | accuracy (unclear) | none clean | closed-book; counterfactual subset untestable by retrieval | no harness, no corpus, 2.85k, no license |

### Recommended rollout (English-default, both tracks)

**Wave 1 — GREEN, do first (days, not weeks; mostly glue):**
- **LegalBench-RAG** (retrieval) — we already run it; lock the protocol (text-embedding-3-large + RCTS), checksum the corpus, report char-span P/R@k. Anchors the retrieval claim.
- **TimeQA + SituatedQA via the MRAG / TempRAGEval harness** — one harness, two datasets, published EMNLP-2025 baselines (EM/F1, AR@k, ER@k). Anchors temporal *retrieval+QA* with comparable numbers.
- **HippoRAG harness** (HotpotQA/2Wiki/MuSiQue, Recall@2/@5) — the recognized graph-RAG retrieval-credibility bar; ~1 day of glue.

**Wave 2 — YELLOW, the novelty (worth the setup):**
- **VersionQA / VersionRAG** — the only true version-aware comparator; reproduce their 58/64/90 bar and add SAT-Graph-RAG. (fix judge typo; GPT-4.1 judge; Neo4j for their baseline.)
- **TEMPO** — temporal-retrieval metrics (Temporal Coverage@k) + a law sub-domain; register one retriever function; nDCG@10 free, temporal metrics via our Anthropic judge.

**Cite / future, don't run now:** "Can LLMs Time Travel?" (closest legal-temporal peer — cite, optional LAR later), MLEB (bypass-harness NDCG@10 if we want a regulatory-embedding number). **Drop:** HoH (inverted scoring), RegLab (no eval code), TempReason/MenatQA (oracle/closed-book).

**Bottom line on the user's 3 criteria:** the Wave-1 set is **relevant ✓, up-to-date ✓, and fully reproducible without re-implementing anyone's system ✓** (drop our retriever into their released harness + scoring against their published baselines). Wave-2 needs a judge API + minor infra but gives the headline version-aware comparison. Our own Russian-СП amendment benchmark stays the novel contribution; these provide the external, English, reviewer-recognized scaffolding.

## 6. Caveats (honest)

- A few "closest analog" sub-claims were over-specified by subagents and corrected on verification
  (LegalSearch-R1 corpus details; TDBench legal subset). Items flagged ◻️ are single-agent and should be
  spot-checked before citing exact numbers.
- Many 2025–2026 entries are arXiv preprints (TG-RAG, STAR-RAG, MemoTime, VersionRAG, TEMPO, "Can LLMs
  Time Travel?") — directionally authoritative, not yet all peer-reviewed.
- VersionQA is tiny (100 Q) and software-domain; it validates the *task category*, not absolute numbers.
- High Russian-Wikipedia retrieval scores do **not** guarantee good СП retrieval (domain transfer unproven) —
  same-language benchmarks remove the language confound only, not the domain one.
