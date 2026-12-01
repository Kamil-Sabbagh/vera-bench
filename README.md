# VERA-Bench

Code, data and result artifacts for the paper

> **Disentangling Temporal Scoping and Graph Reasoning in Retrieval over Versioned Rules.**
> Kamil Sabbagh, Anastasia Volkova, Valentin Khrulkov, Andrey Kuznetsov, Bayar Pak.
> *Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM 2027).*

## What is here

- **VERA-Bench**: a generator of invented, versioned rulebooks (a base clause tree plus an amendment
  event log) with deterministic gold answers. No language model takes part in producing the gold.
  The default release has 36 corpora, 350 questions and 192 paraphrases, plus a real-law anchor of
  141 questions over five UK Acts.
- **A fair-baseline suite and scorer** for question answering over those corpora.
- **A same-ruler evaluation harness** for ECT-QA that compares flat retrieval, a hard temporal filter,
  and three graph systems (TG-RAG, HippoRAG 2, LightRAG) under one reader, judge and embedder.
- **Every result artifact** behind the paper's tables and figures, under `games_bench/data/`.

## Main findings

- On ECT-QA, the three graph systems as shipped score 0.471 to 0.489, the level of retrieval that
  ignores time (0.489). A hard temporal filter over flat retrieval, with no graph, scores 0.729.
- When flat and graph (HippoRAG 2) retrieval are given the same temporal scope, scoping is the larger
  factor (+0.19 to +0.23) and graph ranking adds a smaller gain on top (+0.047). An independent judge
  reproduces both effects.
- On VERA-Bench, TG-RAG shows no significant overall difference from a fair flat baseline, and wins
  the change-tracking category.

The paper is the authoritative statement of results. Several files under `docs/` are working notes
written during the project; where they differ from the paper, the paper is correct.

## Layout

| Path | Contents |
|---|---|
| `games_bench/` | VERA-Bench generator, scorer, baselines, corpora and result files |
| `scripts/` | Evaluation harnesses and analysis scripts |
| `docs/REPRODUCE.md` | Maps each number in the paper to its artifact and command |
| `docs/DATASHEET.md` | Datasheet for the benchmark data |
| `external_benchmarks/fetch_upstreams.sh` | Fetches the third-party systems and ECT-QA at pinned versions |
| `wsdm_paper/` | Figure sources for the paper |
| `src/`, `app_*.py`, `Construction_Documents/`, `docs/TAPIR_README.md` | TAPIR, an earlier structure-aware temporal graph system over construction standards, kept for reference |

## Getting started

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
bash external_benchmarks/fetch_upstreams.sh
cp .env.example .env
```

The deterministic layer (corpus generation, gold derivation, scoring, bootstrap intervals, figures)
needs no model access. Reader and judge runs need an OpenAI-compatible endpoint; API keys are read
from environment variables only. See `docs/REPRODUCE.md` for the command behind each table.

The graph + filter factorial and its independent re-judging:

```bash
python scripts/ectqa_graph_filter.py --demo                 # self-check, no model calls
python scripts/ectqa_graph_filter.py --tag run1             # needs DEEPSEEK_API_KEY
python scripts/ectqa_graph_filter_crossjudge.py             # needs OPENROUTER_API_KEY
```

Stored results: `games_bench/data/ectqa_graph_filter_flash6.json` and
`games_bench/data/ectqa_graph_filter_crossjudge_qwen_instruct.json`.

## Licences

Code is released under the MIT licence (`LICENSE`). Benchmark data and result artifacts are released
under CC BY 4.0 (`LICENSE-DATA`). ECT-QA and the third-party systems are not redistributed here; they
are fetched from their authors' releases and remain under their own licences.

## Citation

See `CITATION.cff`.
