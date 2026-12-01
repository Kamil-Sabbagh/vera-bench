# Reproducibility — VERA-Bench + the WSDM paper (every table and figure)

This manifest maps **every number in the paper** to the artifact that stores it and the exact
command that regenerates it (supervisor review MW7). Two layers:

- **Deterministic layer** (no LLM, no network): VERA-Bench generation, gold derivation, scoring,
  bootstrap CIs, figures. Bit-exact from a clean clone.
- **LLM layer** (needs an OpenAI-compatible endpoint in `.env` + the third-party systems):
  reader/judge runs. Model identities and run dates are pinned inside each result JSON
  (`provenance` blocks); temperature 0 throughout.

## Environment

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # requirements-lock.txt = frozen env
bash external_benchmarks/fetch_upstreams.sh   # HippoRAG / Temporal-GraphRAG(+ECT-QA) / VersionRAG at pinned SHAs
cp .env.example .env                          # set LLM_BASE_URL / OPENAI_API_KEY for LLM-layer runs
```

Readers/judges: deepseek-chat (public API) and Qwen3-235B-A22B-Instruct-2507 (site-specific
endpoint: set `QWEN_BASE_URL` / `QWEN_API_KEY`; the tunnel command, if any, is site-local and
supplied via `QWEN_TUNNEL_CMD`). Embedders: `intfloat/e5-large-v2` and `all-MiniLM-L6-v2`, both
local. Generation seeds: corpus `seed=7`; bootstraps use the seed recorded in each artifact.

## Scorer integrity (run before anything else)

```bash
.venv/bin/python -m games_bench.v4h_gen                 # regenerate + verify: 36 games, 350 questions, 0 failures
.venv/bin/python scripts/scorer_mutation_audit.py       # 225 value items: gold passes, wrong-number fails, stripped fails
```

## Paper table/figure → artifact → command

| paper item | artifact (games_bench/data/) | regenerate |
|---|---|---|
| Table 3 gradient: naive/vtext/vaware | `tgrag_ectqa_vtext_deepseek_e5-large.json` | `python scripts/tgrag_ectqa_eval.py --modes naive,vtext,vaware --reader deepseek-chat --embedder e5-large` |
| Table 3: TG-RAG (clean answers) | `tgrag_ectqa_tgragclean_deepseek_e5-large.json` | `python scripts/tgrag_ectqa_eval.py --modes tgrag --reader deepseek-chat --embedder e5-large --out tgrag_ectqa_tgragclean_deepseek_e5-large.json` |
| Table 3: HippoRAG 2 / LightRAG | `tgrag_ectqa_{hipporag,lightrag}_deepseek_e5-large.json` | same runner, `--modes hipporag` / `--modes lightrag` |
| Table 3: closed-book (ECT-QA) | `tgrag_ectqa_closedbook_deepseek-chat.json` | `python scripts/tgrag_closedbook.py` |
| Table 3 CIs + paired deltas + company-cluster check | (recomputed from the above) | `python scripts/tgrag_ci.py <artifact> [--by-company]` |
| §5.5 cross-judge (identical bytes) | `tgrag_crossjudge_qwen_instruct.json` (July, capped-answer era) + `tgrag_crossjudge_clean_qwen_instruct.json` (clean re-collection, 4,591 judgments) | `python scripts/tgrag_crossjudge.py --judge qwen_instruct --workers 8` (`--repair` re-judges transient-failure holes) |
| §5.7 retrieval-only decomposition (graph retrieval + shared reader/12K budget) | `tgrag_ectqa_retrievalonly_deepseek_e5-large.json` | `python scripts/ectqa_retrieval_only.py` (needs the three graph stores) |
| §5.7 same-revision flat replicates + vaware fallback telemetry | `tgrag_ectqa_naive_vtext_rev2_deepseek_e5-large.json`, `tgrag_ectqa_vaware_telemetry.json` | `python scripts/tgrag_ectqa_eval.py --modes naive,vtext --reader deepseek-chat --embedder e5-large --out …rev2….json` / `--modes vaware …` |
| §5.7 revision-robustness paired deltas | (recomputed from the above) | `python scripts/ectqa_paired_delta.py --a …vaware_telemetry.json --field-a vaware --b …rev2….json --field-b naive` (and analogous pairs) |
| §5.6 Direction B — PRIMARY (text router) | `tgrag_verabench_full36_textrouter.json` | `python scripts/tgrag_verabench.py` then `python scripts/rescore_verabench.py …full36.json` then `python scripts/verab_textrouter_rerun.py` |
| §5.6 Direction B — oracle-router bound | `tgrag_verabench_full36_rescored.json` | (step 2 above) |
| §5.6 router derivability (276/300; 24 divergences) | `verab_router_derivability.json` | `python scripts/verab_router_derivability.py` |
| §5.6 fresh-seed confirmation (18 unseen games; frozen protocol) | `verab_freshseed_confirm.json` | `python scripts/tgrag_verabench.py --na 12 --nb 6 --fresh-seed 4242 --router text --out games_bench/data/verab_freshseed_confirm.json` |
| §5.6 fresh-seed CIs + Bonferroni rule (every prose number) | (recomputed from the above) | `python scripts/verab_freshseed_ci.py` |
| Table 3 TG-RAG paired Δ vs naive (cross-artifact question join) | (recomputed from Table 3 artifacts) | `python scripts/ectqa_paired_delta.py --a games_bench/data/tgrag_ectqa_tgragclean_deepseek_e5-large.json --field-a tgrag --b games_bench/data/tgrag_ectqa_vtext_deepseek_e5-large.json --field-b naive` |
| §5.6 agentic-flat on relative_date/reenact | `verab_agentic_extras.json` | `python scripts/verab_agentic_extras.py` |
| §5.6 VersionRAG native (0.533, full 36) | `sat_versionrag.json` | `python scripts/sat_versionrag_eval.py` |
| §3 closed-book floor (VERA, 350) | `verab_closedbook_350.json` | `python scripts/verab_closedbook_350.py` |
| §3 matched-difficulty probe (24 invented Q/model) + legacy v4 contamination block (0/274, superseded) | `v4h_probe_report.json` / `v4_probe_report.json` | `python -m games_bench.v4h_probes` / `python -m games_bench.v4_llm_probes` |
| §4 retrieval/scale/extraction/cross-doc settings | `sat_fair_rag*.json`, `sat_llm_extraction*.json`, `sat_crossdoc_agentic*.json` | `python scripts/sat_fair_rag_eval.py [--pool]`, `python scripts/sat_llm_extraction.py`, `python scripts/sat_crossdoc_agentic2.py --seeds 3` |
| §4 preamble BM25 lexical check (0.598 vs dense 0.96, L1) | `sat_bm25.json` | `python scripts/sat_bm25_eval.py` |
| §4.3 multi-reader TOST | `sat_multireader_l2.json` + `sat_multireader_tost_sensitivity.json` | `python scripts/sat_multireader_l2.py` (rows now carry qid + answer + error rows) |
| §4.5 / Fig 3 scale tiers (SAME-SAMPLE: n=120/tier all systems) | `sat_scale_tiers.json` | `python scripts/sat_scale_tiers.py --tiers S,M,L --focus 4` then (reader line) `python scripts/sat_reader_line.py --focus 4` — merge refuses sample mismatches |
| §3 real-law anchor | `anchor_multi.json` | `python -m games_bench.v4_anchor_multi` |
| all paper figures | `wsdm_paper/figures/*` | `python wsdm_paper/make_paper_figs_v2.py` |

## Known caveats (stated honestly)

- The paper's canonical local encoders are exactly reproducible; historical OpenAI-embedding runs
  are marked superseded in the artifacts and not cited.
- LLM-layer reruns reproduce point estimates up to provider-side model drift; artifacts pin
  model IDs + run dates. Single-run LLM cells are labeled as such in the paper.
- The `tgrag_verabench_full36.json` original (pre-scorer-fix, oracle router) is retained for the
  audit trail; the paper cites only the `_rescored` (oracle bound) and `_textrouter` (primary)
  derivatives.
