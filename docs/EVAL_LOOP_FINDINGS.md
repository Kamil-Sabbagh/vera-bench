# eval-improve-loop — findings ledger

Adversarial-reviewer findings tracked across cycles. Status: `open` · `in-progress` · `resolved` · `needs-human`.
`autonomous=no` findings (real data / human studies / external compute) go straight to `needs-human`.

Both cycle-1 reviewers returned **`reject`** (independent, fresh). Merged + deduped backlog below.

> ⚠️ **ROUND-2 CORRECTION (cycle 5):** after Families A/B/C were added, two fresh reviewers rejected again and were
> RIGHT — the "structural families beat a fair baseline (100 vs 0)" claim (H2/H8 below) was **construct-invalid**
> (strawman baselines + a gold `Op.parent` read + post-renumber-only sampling). The decisive fair re-measurement
> (v1.5) shows **OURS ties genuinely-fair baselines (Δ=0) on all three families**. **H2/H8's "advantage" status is
> RETRACTED.** See the "Round 2" section at the bottom. The real, surviving contribution is **version-awareness**
> (OURS +84.6 vs flat, +69.1 vs version-filter), not graph/hierarchy structure.

| id | seen | sev | category | status | attempts | issue (short) | resolution / note |
|----|------|-----|----------|--------|----------|---------------|-------------------|
| H1 | c1 | high | leakage | **resolved** (c1) | 1 | cross_ref OURS path read GOLD edge `corpus.at(v).xrefs[...]` (evaluate_honest ~131) instead of resolving the rendered §-label from ingested text → hidden oracle; contradicted "de-oracled" | RESOLVED v1.1: OURS now strips the breadcrumb, parses the body "§label", resolves via own label_idx (no gold edge). acc@1 UNCHANGED (cross_ref 100, overall 78.2) — text carries the reference, so the oracle was never the cause; real issue is H2 degeneracy |
| H2 | c1 | high | benchmark-validity | **resolved** (c2,c4) | 0 | cross_ref_temporal degenerate: one fixed per-game xref target (penalty article); AMEND_XREF/MERGE/frozen_label/incorporates never exercised → dead machinery presented as capability | RESOLVED v1.4: cross-ref now spans diverse targets across **Family A** (lineage), **Family B** (multi-hop chains), and the penalty refs; `frozen_label`/RENUMBER/lineage/label-reuse all exercised and TESTED. (MERGE/AMEND_XREF remain optional future tasks; the degeneracy + dead-capability critique is addressed.) |
| H3 | c1 | high | baseline/novelty | **resolved** (c2) | 0 | no fair "version-filter + regex(§/version) lookup + xref-label-from-text" baseline; on implicit-PIT OURS = version-filter (Δ0); +41.8 carried by regex + the H1 oracle | RESOLVED v1.2: **FAIR baseline** (version-filter+regex+text-follow) added as a first-class system. On **lineage-aware cross-refs OURS(graph) 100 vs FAIR 0** (main+held) → the method's value over the fair baseline is demonstrated. implicit-PIT remains an honest tie (point-in-time w/o structure = version-filtering) |
| H4 | c1 | high | benchmark-validity | open | 0 | corpus manufactures version-blindness: consecutive editions differ by ~one integer (1518 units → ~212 templates); the 0–8% flat cap is a generator artifact, not real versioned retrieval | generate realistic inter-version edit distance; report effect vs inter-version similarity |
| H5 | c1 | high | circularity | open | 0 | router mode=100% only because classify_mode regex-matches questions.py's own templates; "held-out seed" reuses identical templates (reseed, not generalization) | paraphrase/LLM-rewrite queries the router wasn't authored against; propagate router errors into scores; rename held-out → reseed-stability |
| H6 | c1 | med | statistics | open | 0 | bootstrap ignores clustering (8 games, near-dup items, n=8 version_index); significance is vs a ~0 floor, not the fair baseline; deterministic 0/100 endpoints reported as measured | clustered (resample-games) bootstrap; effective-n per category; CIs vs fair baseline |
| H7 | c1 | med | overclaim | open | 0 | doc inconsistencies: GAMES_BENCHMARK_DESIGN still shows the SUPERSEDED oracle-router table as "final"; "parity/=VersionRAG" persists despite TOST downgrade; "closed-book=0 proves no leakage" is a tautology for an ID-match metric | retract oracle table inline; replace parity language w/ TOST wording; drop the closed-book=leakage claim |
| H8 | c1 | med | novelty | **in-progress** (c2,c3) | 0 | core idea reduces to query-conditioned metadata filter + exact lookups; "graph/structure-aware" framing unsupported (single hard-coded edge type) | c2 **Family A** (graph necessary: lineage cross-ref +100 vs fair) and c3 **Family C** (hierarchy necessary: +53/+75 vs flat) demonstrate capabilities a metadata-filter CANNOT do. Remaining: Family B multi-hop; honest doc reframe (H7) |
| N1 | c1 | high | baseline | needs-human | 0 | faithful VersionRAG/GraphRAG/BM25 head-to-head ON Games missing | needs external services (Neo4j/Milvus), paid API, model downloads — out of autonomous scope |
| N2 | c1 | high | benchmark-validity | needs-human | 0 | external validity: real-СП replication + human-validated/independent test split | needs real versioned data + human annotation study — out of autonomous scope |

## Round 2 (cycle 5) — reviewers re-rejected the richer benchmark; honest correction applied

| id | sev | category | status | issue | resolution (v1.5) |
|----|-----|----------|--------|-------|-------------------|
| R1 | high | baseline | **resolved** | Family A/B FAIR baseline was a strawman (forced to resolve citations at QUERY time while OURS resolved at INGEST) | Added **FAIR-ingest** (same ingest-time reference-linking OURS does). Result: **OURS = FAIR-ingest = 100 (Δ0)** on lineage + multihop, both corpora |
| R2 | high | leakage | **resolved** | OURS Family C read the GOLD `Op.parent` field | Section now reconstructed from **ingested chapter headings only** (matches gold parent for 100% of Family-C articles); OURS & FAIR-aug share it |
| R3 | high | baseline | **resolved** | Family C FAIR was denied the section name (withheld signal) | Added **FAIR-augmented-chunk** (parent heading prepended — standard practice). Result: **OURS = FAIR-aug = 100 (Δ0)** |
| R4 | high | benchmark-validity | **resolved** | Family A/B questions sampled ONLY at post-renumber versions (baseline guaranteed to fail) | **Uniform** version sampling. Query-time baseline is now **100 pre-renumber / 0 post** (honest), not 0 by selection |
| R5 | high | novelty | **acknowledged (honest negative)** | "graph/structure-aware" = standard ingest-time reference-linking + augmented chunking; no real graph traversal advantage | Confirmed: structural advantage is a **TIE** vs fair baselines. Reframe the contribution as **version-awareness** (real: +84.6 vs flat, +69.1 vs version-filter), not structure |
| R6 | med | statistics | **resolved** (c6) | bootstrap over template-clone items; CI[100,100] deterministic; held-out is a reseed | c6: added **clustered (resample-by-game) bootstrap**; the version-aware contrast SURVIVES it — OURS−flat +78.9 [74.7,82.9], OURS−version-filter +61.5 [60.2,62.8] (8 clusters). Structural families are deterministic mechanism demos (tie anyway). |
| R7 | med | hygiene | **resolved** (c6) | Family A queries leaked the internal "(citing source)" role tag | c6: bare_phrase() applied to Family A; 0 role-tag leaks verified on both corpora |
| H5 | r1 | high | circularity | **resolved — honest negative** (c6) | router mode=100% is template self-match, not robustness; "held-out" is a reseed of the same templates | c6: **router-paraphrase robustness test** (games_bench/router_robustness.py). Under non-canonical phrasing: version-parse **90.5%→0%**, OURS overall **88→7**, version-aware cats **75→~18** → OURS collapses toward version-blind. HONEST NEGATIVE: the version-aware advantage is largely **regex template-matching**; paraphrase robustness (e.g. an LLM router) is **untested**. |
| R8 | high | baseline | needs-human (= N1) | no faithful version-aware SPECIALIST baseline on Games; only author-built baselines | run VersionRAG/GraphRAG natively on Games (Neo4j/Milvus/API) |
| R9 | high | external-validity | needs-human (= N2) | all evidence from one synthetic generator; faithfulness of renumber+reuse to real corpora unestablished | real-СП replication |

**Net honest state after cycle 5:** the benchmark + eval are now leakage-free and use fair baselines; the
**structural/graph claim is a tie (retracted)**; the **version-awareness claim is real and significant**. The
remaining path to an A\* "accept" is **needs-human** (R8/N1 specialist baselines, R9/N2 real data) plus the open
research question of whether any task makes the graph *genuinely* necessary against a fair ingest-linking baseline
(the obvious candidates tie). The autonomous loop has reached its honest limit on the *structure* claim.
