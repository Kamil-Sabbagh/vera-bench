# VersionQA Change-Retrieval Bridge — design memo (workflow-generated, code-grounded)

> Verdict on the 'action-node' claim: PARTIAL (right fix, wrong mechanism). The win may be router
> bug-fixes, not the change node — build the control first, then ablate. See §6.

All load-bearing anchors are confirmed. The key findings are grounded:
- `versionqa_eval.py:212-226` builds the "version KG" as embedding-cosine-diff change chunks (no action node, no LLM, no heading alignment) — this is precisely what the failure-dump audit blames.
- `sp_graph_loader.py:322-337` is the deliberate cross-edition-disable comment; `:381-469` is the shared Action+chain code path.
- `versionqa_ci.py` already exists and computes paired bootstrap CIs (the adversarial-check infrastructure).

I have everything needed. Writing the memo.

---

# DECISION MEMO: Change-Retrieval Gap, the "Action-Node" Claim, and a Bridge for VersionQA

Scope: reconciles three audits (our architecture, VersionRAG's change-extraction, the `ours-routed` failure dump) into a verdict, a precise gap statement, ranked bridge designs, a fairness assessment, an implementation plan, and an adversarial check. Evidence is cited at file:line; where the audits and the code disagree, the code wins.

---

## 1. VERDICT on the lead's claim — **PARTIAL (the conclusion is right; the stated mechanism is wrong)**

**The claim, restated:** "Our system represents amendments as Action nodes carrying the change text + embedding; on full-version updates (VersionQA) we create version nodes WITHOUT the Action/change node, so change info is lost — that's why change retrieval works for amendments but fails for full-version updates."

**What is TRUE:**
- Change retrieval on VersionQA is genuinely broken: `ours-routed` scores **0.10** on Change-Retrieval(explicit) and **0.30** on Change-Retrieval(implicit), versus VersionRAG's 0.90 / 0.60 (failure-dump scoreboard). The dominant cause is confirmed: in **9/9** Change(e) failures the retrieved context is a *version snapshot for the wrong version* and contains **no change/diff record at all**; the asked-about version is absent from context in **0/9** cases.
- The repair the lead is pointing at — "we need a per-version change node that retrieval can target by (topic, version, change)" — is the correct diagnosis (failure-dump conclusion).

**What is FALSE (per the architecture audit, verified against code):**
1. **Action nodes do NOT carry an embedding.** Embeddings are built only over active-leaf CTV TextUnits (`build_sp_hierarchical_embeddings.py:62-191`); `Action` is never matched or encoded. "Action node holding the embedding of the change" is false. The amendment's new text becomes retrievable only because it is *also* written into the v2 CTV's TextUnit (`sp_graph_loader.py:456-460`), which is what gets embedded.
2. **The Action node is NOT amendment-only, and full-version updates do NOT skip it.** Real Изм (`sp_graph_loader.py:381-469`) and synthetic re-issues/new-versions (`ingest_synthetic_changes.py:117-131`) create Action + `SUPERSEDES`/`RESULTED_IN`/`TERMINATED` through the *same* shaped Cypher. There is no branch that builds a v2-successor chain while skipping the Action.
3. **The one genuine "no Action" path is loading a real OCR'd new edition** (`_load_components`), but there it creates fresh `original` v1 nodes and — by deliberate design (`sp_graph_loader.py:322-337`) — does **no** cross-edition linking at all (no v2, no SUPERSEDES). So information isn't "lost via a missing Action"; cross-edition linking was never attempted because clause renumbering across editions made naive linking produce wrong text.

**Crucial reconciliation — the claim is being tested on the wrong codebase.** The Action/CTV machinery above (`sp_graph_loader.py`, `ingest_synthetic_changes.py`) is the **Russian construction-norms (СП) graph**. The VersionQA numbers that triggered this whole discussion come from a **completely separate harness** — `scripts/versionqa_eval.py` — which does **not** build a Neo4j graph, has **no Action nodes, no CTV/SUPERSEDES, no Neo4j at all**. Its "version KG" is an in-memory embedding-cosine diff:

```python
# versionqa_eval.py:223-224
maxsim = (E[cur] @ E[prev].T).max(axis=1)
changed_idx[(topic, v)] = [int(cur[j]) for j in range(len(cur)) if maxsim[j] < args.tau]
```

So the real reason VersionQA change-retrieval fails is **not** "we built version nodes but forgot the Action node." It is: **the VersionQA harness never builds an Action/change artifact in the first place — it only flags whole chunks as "changed" by a cosine threshold, and at change-query time routes to those raw chunks.** When the cosine-diff finds nothing for the target version (or the version/topic router misfires), it falls back to the latest snapshot, and the answerer refuses.

**Verdict: PARTIAL.** The lead's *recommendation* (build a real per-version change node) is correct and is the highest-value fix. The lead's *mechanism* ("Action nodes carry embeddings; full versions skip the Action") is not what the code does, and conflates the СП graph (which has shared Action machinery) with the VersionQA harness (which has no Action machinery at all). Do not put the false mechanism in a paper.

---

## 2. The gap, stated precisely

**Missing artifact:** In the VersionQA pipeline (`versionqa_eval.py`) there is **no change/action node**. For each `(topic, version)` the system stores only a *list of chunk indices* deemed "new/changed" by `maxsim < tau` (`:214-224`). That object:
- has **no synthesized change text** (it is the raw current-version chunk, e.g. a 1800-char snapshot blob);
- has **no change-specific embedding** (it reuses the snapshot chunk's embedding — `E[cur]`, the same vector used for point-in-time retrieval);
- has **no provenance/first-seen edge** (a chunk is tagged with the version it appears in, not the version it was *introduced* in).

Contrast with VersionRAG, which builds exactly this artifact: a `Change{name, description, origin}` graph node, tagged to the **new** version, attached as `Version-[:HAS_CHANGES]->(:Changes)-[:INCLUDES]->(:Change)` (`versionrag_indexer_graph.py:179-200`), **and** independently embedded into Milvus as `type="change"` over `name + "\n" + description` (`versionrag_indexer.py:46-57`). Change retrieval then does vector search over those change vectors *plus* an exact graph listing (`versionrag_retriever_db.py:128-178`).

**Why this breaks change retrieval (tied to the dump):**
- **Change(e), 9/9:** the cosine-diff either flags nothing for the target version or the router targets the wrong version, so retrieval falls back to "latest snapshot." Recurring artifact: the v5.3.5 release blob returned for v5.3.3 / v5.3.4 / Spark questions. There is no change node to retrieve, so `qver_in_ctx = False` in 0/9 and the answerer refuses (9/9 refusals → judge 0).
- **Change(i), 7/7:** when a "change-ish" chunk *is* retrieved it is version-mistargeted (4/7, e.g. the 19.9.0 chunk for a 16.20.2 question) because chunks carry only the version they appear in, not a first-introduced edge; the rest (3/7) get the latest snapshot.
- **Compounding (not root) causes:** intent misrouting (≥4/9 of (e) routed `intent=latest` despite explicit "what change…"; `route()` at `:241-254`) and `topic=None` for Spark (≥4 cases) so Bootstrap chunks were returned for Spark questions (`detect_topic` at `:71-76` has no Spark vocabulary, and the corpus loader at `:48-53` only parses node/bootstrap `.md`, not Spark PDFs).

Net: the **single missing capability** is a per-version change node carrying synthesized change text + its own embedding + a first-seen tag, targetable by (topic, version, "change"). Everything else (intent/topic routing) is a smaller, separable fix.

---

## 3. The BRIDGE — design options to synthesize a change node from consecutive full versions

All three build the missing artifact: a **ChangeRecord** per `(topic, version)` carrying its own text and embedding, plus a first-seen tag, retrievable independently of version snapshots. They differ in alignment and how the change text is produced. "Novelty risk" = risk we are just re-implementing VersionRAG and therefore can't claim a contribution.

### Option A — Structural (heading/anchor) alignment + per-section deterministic diff
- **Align:** Parse each version into a heading/anchor tree (markdown `#`/`##`, release-note bullets, ERR_* / API anchors). Match sections across consecutive versions by heading-path + fuzzy title (and our existing СП structural IDs where applicable). This is alignment VersionRAG explicitly does **not** do (it uses `DeepDiff` over `splitlines(..., ignore_order=True)` of whole blobs — `versionrag_indexer_extract_changes.py:164-168`).
- **Compute change:** Per aligned section, deterministic token/line diff → `added / removed / modified`, with the section anchor as a stable key.
- **Deterministic?** Fully deterministic. No LLM at index time.
- **Stores:** `ChangeRecord{anchor, status∈{added,removed,modified}, old_text, new_text, version_introduced}`; **embedding** over `"[{anchor}] {status}: {new_text or removed_text}"`.
- **Retrieval:** change query → vector search over ChangeRecord embeddings filtered by (topic, version, optional anchor) **and** exact graph/table listing by version; "when introduced" answered by `version_introduced` (the section's first appearance) — a real first-seen tag, which VersionRAG lacks.
- **Cost:** Low. One parse + diff pass; no LLM tokens at index time. Cheapest and most reproducible.
- **Novelty risk:** **Low.** Structural alignment + preserved `status` + explicit `version_introduced` are three concrete deltas over VersionRAG's blob-diff-with-dropped-status. This is also continuous with our СП structural philosophy.
- **Weakness:** Brittle when headings are renamed/renumbered across versions (the exact failure that killed our СП cross-edition linking — `sp_graph_loader.py:322-337`); raw diff text is less fluent than an LLM summary, which can hurt the embedding's match to natural-language questions.

### Option B — LLM-summarized change node per aligned section
- **Align:** Same structural alignment as A (or, in the degenerate case, VersionRAG's whole-doc diff).
- **Compute change:** Feed each aligned section's diff to one LLM call → `{name, description}`. This is exactly VersionRAG's core step (`versionrag_indexer_extract_changes.py:102-148`).
- **Deterministic?** LLM-based (temp 0, JSON mode).
- **Stores:** `ChangeRecord{name, description, version_introduced}`; embedding over `name + "\n" + description` — natural-language text that matches natural-language questions well.
- **Retrieval:** same as A.
- **Cost:** Medium–high. One LLM call per aligned section per version pair (VersionRAG's is per version pair over the whole doc). Non-reproducible across runs unless cached.
- **Novelty risk:** **High.** If alignment degrades to whole-doc diff, this *is* VersionRAG. The only differentiators would be section-level granularity and a first-seen tag — thin for a paper claim.
- **Weakness:** Reviewers will say "you re-implemented VersionRAG and it tied." Best embedding↔question match, worst novelty story.

### Option C — Hybrid: structural alignment + deterministic diff, with LLM summarization gated to changed sections only **(RECOMMENDED, RANK 1)**
- **Align:** Structural (Option A).
- **Compute change:** Deterministic diff per aligned section (A). Then a **gated** LLM pass that fires **only on sections the diff flagged as changed** (not the whole corpus) → a one-line `summary`. Cache by `(anchor, old_hash, new_hash)` so re-runs are free and deterministic-given-cache.
- **Deterministic backbone, LLM only as an enrichment layer.** If the LLM is disabled, the system still works on the deterministic diff text (this is the ablation lever in §6).
- **Stores:** `ChangeRecord{anchor, status, old_text, new_text, summary, version_introduced}`; embedding over `summary` if present else `"[{anchor}] {status}: {new_text}"`.
- **Retrieval:** vector search over ChangeRecord embeddings (topic+version+anchor filter) **+** exact graph/table listing by version; first-seen tag for "when introduced."
- **Cost:** Medium, bounded — LLM fires only on changed sections, fully cached.
- **Novelty risk:** **Low-medium and defensible.** The contribution is *structural alignment + deterministic diff as the backbone, LLM only to phrase the delta*, plus a first-seen provenance edge and preserved `status`. That is a clear, ablatable delta over VersionRAG's "blob diff → LLM" with dropped status and no provenance.
- **Why #1:** keeps Option A's reproducibility and novelty story, recovers Option B's embedding-quality benefit on exactly the sections that matter, and gives a clean ablation (deterministic-only vs +LLM) that isolates our structural contribution from the LLM's.

**Ranking:** **C > A > B.** C dominates A on retrieval quality at bounded cost while keeping A's novelty and reproducibility; B has the best raw embedding match but the worst novelty story and highest cost, and risks being indistinguishable from VersionRAG.

---

## 4. Fairness framing — the lead's "treat all VersionQA updates as strictly new versions (non-amendment)"

**Is it honest/defensible?** **Yes, with a hard scope limit.** VersionQA documents (Node.js, Bootstrap, Spark release notes) genuinely have no explicit delta text — each version is a full document. Treating each as "a strictly new version" with no amendment directive is the *correct* modeling of that data and matches how VersionRAG itself treats the corpus. It is a fair test of **version-handling** (ordering, version-scoped retrieval, point-in-time descent), and the existing results support a real claim there: `ours-routed` beats `ours-flat` by +30 to +35 on point-in-time Version-Specific questions (failure-dump project context), which the `versionqa_ci.py` paired-bootstrap harness can certify as significant.

**But there is a sharp boundary the proposal must not cross.** Our СП "amendment-specific machinery" — the Action node, `new_text`/`old_text`/`op_type`, the `RESULTED_IN`/`TERMINATED`/`SUPERSEDES` chain — is **fed by parsed amendment directives** (`sp_parser.py` extracts `AmendmentOp` with explicit delta text). On VersionQA there is **no delta text**, so that machinery has **no input**. The current VersionQA harness doesn't even instantiate it (it's a separate, graph-free script). Therefore:

- **What we CAN claim under this framing:** "Our version-routing architecture (version-scoped, point-in-time-aware retrieval) improves point-in-time / version-specific QA over version-blind flat retrieval (+30–35, CI-certified), evaluated on a full-document versioned corpus by treating each edition as a new version." This is honest and supported.
- **What we CANNOT claim:** "Our amendment **change-modeling** (Action nodes carrying change text/embedding) transfers to and helps full-version Change Retrieval." It does not — because on VersionQA there *is no amendment directive to populate it*, and the change-retrieval numbers are 0.10/0.30. Treating updates as "strictly new versions" specifically **removes** the amendment machinery from the test, so any change-retrieval result under this framing tests **whatever change-synthesis we bolt on (the bridge)**, *not* our amendment architecture.

**The trap to avoid:** presenting the bridge's ChangeRecord as if it were "the same Action-node architecture, just applied to versions." It is not — it is a *new* component (diff-derived change synthesis) that VersionRAG already has. The honest framing is: "On amendment corpora (СП) we exploit explicit deltas via Action nodes; on full-version corpora with no deltas we **synthesize** an equivalent change record from structural diffs (the bridge). We evaluate version-routing on VersionQA fairly; change-synthesis is an added, separately-credited capability, compared head-to-head with VersionRAG."

---

## 5. Concrete implementation plan for Option C (against the existing harness)

Target file: `scripts/versionqa_eval.py`. **What to replace:** the cosine-diff "version KG" at lines **212-226** (`changed_idx` via `maxsim < tau`) and the change/listing retrieval branches at **266-289**. Everything else (corpus load `:189-203`, judge/answerer `:94-139`, CI dump `:303-324`) stays.

1. **Structural parse (replaces nothing; adds a parser).** Add `parse_sections(text, topic) -> list[Section{anchor_path, title, body}]`. For `.md`: split on `^#{1,6}` headings and release-note bullet groups; anchor_path = heading breadcrumb. For ERR_* docs: anchor = the `ERR_*` token (regex over `:74` vocabulary). Keep it deterministic and topic-aware.

2. **Cross-version section alignment.** For each topic, order versions with the existing `ver_tuple` (`:46`). For consecutive `(v_prev, v_cur)`, match sections by exact anchor_path, then fuzzy title (rapidfuzz ≥ threshold). Unmatched-in-cur = `added`; unmatched-in-prev = `removed`; matched-with-different-body = `modified`.

3. **Deterministic per-section diff → ChangeRecord.** For `modified`, compute a line/token diff (`difflib`, *not* `ignore_order` — preserve position, unlike VersionRAG). Build `ChangeRecord{topic, version=v_cur, anchor, status, old_text, new_text}`. Set `version_introduced`: for `added`, `v_cur`; for content carried forward, the earliest version where its anchor first appeared (first-seen scan over the ordered version list).

4. **Gated LLM summary (the only LLM at index time).** For each ChangeRecord, call `answer_llm`-style one-shot (reuse `call_llm`/`src.llm_client`, temp 0) → one-line `summary`, **only** for changed sections, cached on disk by `(anchor, sha1(old_text), sha1(new_text))`. Add `--no-llm-change` flag to skip (ablation).

5. **Embed ChangeRecords as their own vectors.** Build `CE = enc([summary or f"[{anchor}] {status}: {new_text}" for each ChangeRecord])`, cached to `_vqa_changeemb_*.npy` alongside the existing `_vqa_emb_*.npy`. This is the artifact the current harness lacks — a change-specific embedding distinct from `E` (snapshot embeddings).

6. **Rewire retrieval (`retrieve`, replace `:266-289`).**
   - `intent=="change"`: vector-search the query against `CE` filtered to `(topic, version==named or latest)`; return the ChangeRecords' `summary + new_text`, each prefixed `[change in {topic} {version}, {anchor}, {status}]`. Fall back to predecessor+target snapshot only if zero ChangeRecords.
   - `intent=="listing"`: search `CE` across all versions of the topic, return ordered by `version_introduced`; prepend the version list (keep the existing `:282` line). "When introduced" now reads `version_introduced`, not the appearance version.

7. **Fix the two compounding routers (cheap, do alongside):** add Spark vocabulary to `detect_topic` (`:71-76`) and Spark-PDF loading to the corpus loader (`:48-53`, via `pypdf` as the docstring already anticipates); and in `route` (`:250-253`) make an explicit-change phrase ("what change/what was upgraded/refactored") force `intent="change"` even when no version is named, so it stops defaulting to `latest`. These alone recover the ≥4 topic-misroute and ≥4 intent-misroute cases without any bridge.

8. **Keep the dump + CI loop unchanged.** The per-question dump (`:322-323`) already records `context`/`answer`/`score`; `scripts/versionqa_ci.py` already computes paired bootstrap CIs and `ours-routed − VersionRAG` style contrasts. Add a `VersionRAG` contrast line to `:67-69` for the head-to-head.

---

## 6. Adversarial check — how the bridge could be a non-result, and what would prove it helps

**Ways it fails or is a non-result:**
1. **Alignment collapse → re-implements VersionRAG.** If structural parsing degrades (release notes are flat bullet lists with weak headings; Bootstrap/Spark notes often are), section alignment falls back to whole-doc diff and Option C becomes Option B becomes VersionRAG. Mitigation/proof: measure section-match rate per topic; if < ~60%, the structural claim is unsupported and we must say so.
2. **The win is the routers, not the change node.** §5 step 7 (Spark topic + change-intent) could recover most of the 0.10→? gain on its own. If so, the ChangeRecord adds little and the contribution is "we fixed two routing bugs," not "we synthesized change nodes." This is the **most likely non-result** and must be controlled for.
3. **First-seen tag is wrong.** If a section's anchor is renamed across versions, `version_introduced` mis-attributes — the exact failure mode documented in `sp_graph_loader.py:322-337`. Could make Change(i) worse, not better.
4. **CI swamps the effect.** With n=10 per change category, a move from 0.10 to e.g. 0.40 is ±~0.30 at 95% — the paired CI for `ours-routed − VersionRAG` will likely still include 0. A single-run improvement is not evidence.
5. **Judge/answerer noise.** The refusal→0 dynamic means a marginally-relevant change node could flip refusals to weak-but-judged-correct answers, inflating the score without real retrieval improvement.

**Ablations / CIs that would actually prove it (run all via `versionqa_ci.py` on the per-question dump):**
- **A1 — Isolate the change node from the routers.** Two arms, both with the §5-step-7 router fixes applied: `ours-routed+routerfix` (cosine-diff change list, as today) vs `ours-routed+routerfix+changenode` (Option C). The **paired** contrast on Change(e)+Change(i) isolates the ChangeRecord's marginal contribution. If its CI includes 0, the change node is not the win — report that honestly.
- **A2 — Isolate structural alignment from LLM (the novelty test).** `--no-llm-change` (deterministic diff text embedded) vs full Option C. If the deterministic arm already matches VersionRAG, we have a *cheaper, reproducible* result — a legitimate, publishable contribution distinct from VersionRAG. If only the LLM arm wins, novelty over VersionRAG collapses (Option B problem).
- **A3 — Head-to-head with CI.** Add the `ours-routed − VersionRAG` paired contrast to `versionqa_ci.py:67-69`, per change category and combined. Pre-register the combined Change(e)+Change(i) (n=20) as the primary endpoint to get the tightest CI; per-category (n=10) as secondary.
- **A4 — Mechanism check, not just score.** From the dump, programmatically verify the fix mechanism: fraction of change-question contexts that now contain a change record (target: ↑ from 0/9) **and** contain the asked-about version (target: ↑ from 0/9). A score gain *without* these going up is a judge/answerer artifact (failure mode 5), not real retrieval improvement.
- **A5 — Provenance correctness.** On Change(i) "when introduced" questions, directly check `version_introduced` against gold; report accuracy of the first-seen tag separately, since renaming (failure mode 3) attacks exactly this.

**Honest bar for claiming success:** the bridge helps **only if** A1 shows the ChangeRecord's *marginal* paired contribution (over router fixes) has a CI excluding 0 on the n=20 combined endpoint, **and** A4 confirms the mechanism (change record + correct version now present in context). If only the router fixes move the needle, the honest paper claim is "two routing fixes recover most of the change-retrieval gap; synthesized change nodes add a smaller, structurally-motivated increment" — and if A2's deterministic arm matches VersionRAG, that (cheaper, reproducible, with provenance) is the cleanest novelty story to lead with.

---

### Key files
- `scripts/versionqa_eval.py` (the harness to modify; cosine-diff KG at 212-226, retrieval branches 256-298, routers 71-76 / 241-254)
- `scripts/versionqa_ci.py` (paired bootstrap CI harness for the ablations)
- `src/ingestion/sp_graph_loader.py` (СП Action machinery: shared path 381-469; cross-edition-disable rationale 322-337)
- `scripts/ingest_synthetic_changes.py` (synthetic re-issue path; same Action+chain 117-131)
- `scripts/build_sp_hierarchical_embeddings.py` (embeddings only over active-leaf CTV TextUnits; no Action embedding)
- `external_benchmarks/_vqa_dump_te3-small_deepseek_cs1800_k15.json` (failure dump backing the 0.10/0.30 scoreboard)
- VersionRAG reference: `external_benchmarks/VersionRAG/src/indexing/versionrag_indexer_extract_changes.py` (164-168 blob diff; 102-148 diff→change LLM prompt), `versionrag_indexer_graph.py:179-200` (Change schema), `versionrag_indexer.py:46-57` (change embedding)