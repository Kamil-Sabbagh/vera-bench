# TAPIR / SAT-Graph-RAG — Russian СП (construction standards)

> *Structure-aware, temporal Graph RAG over Russian Своды правил (СП).*
> Ask version-aware questions over a temporal knowledge graph of construction
> norms and get grounded, cited answers — with a full step-by-step breakdown of
> how the system planned, queried the graph, and articulated the answer.

This is the **active** version of the project, operating on the Russian
construction-standards corpus. The earlier Brazilian-Constitution version is
preserved under [`legacy/`](legacy/README.md).

---

## What it does

**TAPIR** routes each question two ways over an LRMoo-style temporal graph
(`Norm → Component → CTV (version) → CLV → TextUnit`):

- **Structural / version queries** (a named norm, clause, date, or amendment) →
  deterministic **Cypher** against Neo4j (point-in-time, provenance, history,
  cross-version *diff*).
- **Topical queries** → **embedding** hierarchical descent
  (`boosted = leaf + α·norm + β·section`, multilingual MiniLM).

The Streamlit app's **Query** tab shows the whole pipeline per question:
planning → generated Cypher (or embedding descent) → retrieved clauses →
LLM-articulated answer → an optional LLM narrative of the entire process.

---

## Prerequisites

- **Docker** (for Neo4j) and **Python 3.10+**
- An **OpenAI-compatible LLM endpoint** reachable over an SSH tunnel (the
  articulator + judge call Qwen3). You connect it with **your own** key.
- **The СП corpus is not redistributed here** (`Construction_Documents/ocr/*.mmd`
  and the source PDFs are gitignored for size/licensing). To populate the graph
  you need either the OCR'd corpus or a Neo4j dump — see *Ingest the corpus*.

---

## Quick start

```bash
# 1. Clone + install
git clone <this-repo> && cd sat-graph-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure secrets (your own values — .env is gitignored)
cp .env.example .env
#   edit .env: set NEO4J_PASSWORD, LLM_BASE_URL, LLM_API_KEY, TUNNEL_KEY_PATH

# 3. Start Neo4j (reads NEO4J_PASSWORD from your .env)
docker compose -f docker/neo4j-construction/docker-compose.yml up -d
#   Bolt → localhost:7688, browser → http://localhost:7475

# 4. Populate the graph (needs the corpus — see "Ingest the corpus" below)
python scripts/ingest_construction_corpus.py
#   …or restore a provided Neo4j dump and skip this.

# 5. Connect the LLM tunnel with YOUR key (see "Connect the LLM tunnel")
#   then verify: curl -s -o /dev/null -w '%{http_code}\n' \
#     "$LLM_BASE_URL/models" -H "Authorization: Bearer $LLM_API_KEY"   # → 200

# 6. Run the app
streamlit run app_construction.py --server.port 8502
#   open http://localhost:8502 → Query tab → ask a question
```

---

## Configuration (`.env`)

| Variable | Purpose |
|----------|---------|
| `NEO4J_URI` | Bolt URI of the construction Neo4j (default `bolt://localhost:7688`) |
| `NEO4J_USER` / `NEO4J_PASSWORD` | DB credentials. **Set your own password**; docker-compose and the app both read `NEO4J_PASSWORD`. |
| `LLM_BASE_URL` | OpenAI-compatible endpoint for Qwen3 (via your tunnel, e.g. `http://localhost:4000/v1`) |
| `LLM_API_KEY` | Key for that endpoint |
| `TUNNEL_KEY_PATH` | Path to **your** private key for the SSH tunnel (the key itself is never committed) |

No password is hard-coded in source; the local-dev fallback is only used when a
variable is unset. Always set `NEO4J_PASSWORD` for shared deployments.

---

## Connect the LLM tunnel

The articulator and judge talk to an OpenAI-compatible router on your inference
host, reached over SSH with **your own** private key. The working tunnel script
lives under `scripts/_local/` (gitignored). A minimal equivalent:

```bash
# forward local 4000 → router on the remote host, using YOUR key
ssh -i "$TUNNEL_KEY_PATH" -N -L 4000:<router-host>:4000 <user>@<jump-host>
```

Then set `LLM_BASE_URL=http://localhost:4000/v1` and `LLM_API_KEY=<your-key>` in
`.env`. Verify with the `curl` in step 5 (expect HTTP 200). If the app shows
"LLM endpoint not reachable", the tunnel is down.

---

## Ingest the corpus

`scripts/ingest_construction_corpus.py` runs the full sequence:

1. `load_sp_corpus()` — parse `Construction_Documents/ocr/*.mmd` → Neo4j
2. `scripts/ingest_synthetic_changes.py` — apply synthetic amendments (v2 CTVs)
3. `scripts/build_sp_hierarchical_embeddings.py` — 3-level embeddings (`.npz`)
4. `scripts/build_sp_networkx_cache.py` — NetworkX cache (for the dense baseline)

```bash
python scripts/ingest_construction_corpus.py            # full
python scripts/ingest_construction_corpus.py --graph-only  # step 1 only
```

Because the OCR source is not shipped, the script errors clearly if
`Construction_Documents/ocr/` has no `.mmd` files.

---

## Evaluate the benchmark

```bash
python scripts/evaluate_synthetic_benchmark.py \
    --systems tapir,dense_rag,latest_only --split synth
```

The synthetic СП benchmark (29 version-aware questions across temporal /
topical / cross-reference / syntactical / refusal / diff) lives in
`data/benchmark_synth/`. Routing is **blind** — `SPQueryPlanner` classifies each
question from its text; no task label is injected.

---

## External retrieval benchmark — LegalBench-RAG

A second, independent test of the **retrieval** subsystem on a standard,
expert-annotated English legal-IR benchmark
([LegalBench-RAG](https://github.com/zeroentropy-ai/legalbenchrag)). It validates
that our hierarchical retrieval generalises beyond the Russian СП corpus. Full
method + results: [`docs/LEGALBENCH_RAG_SPIKE.md`](docs/LEGALBENCH_RAG_SPIKE.md).

**1. Download the data** (not redistributed here; gitignored). From the
LegalBench-RAG Dropbox linked in their README, place it as:

```
data/legalbench_rag/corpus/<dataset>/*.txt      # 714 documents
data/legalbench_rag/benchmarks/*.json           # cuad, maud, contractnli, privacy_qa
```

**2. Run the mini benchmark** (194 queries/dataset). The embedder is selectable
with `--model`:

```bash
# open model, fully reproducible, no API key (recommended first run)
python scripts/legalbench_rag_spike.py --per-bench 194 --model intfloat/e5-large-v2

# the paper's exact embedder (needs an OpenAI key — see below)
python scripts/legalbench_rag_spike.py --per-bench 194 --model openai:text-embedding-3-large

# our СП model (small multilingual baseline)
python scripts/legalbench_rag_spike.py --per-bench 194 --model paraphrase-multilingual-MiniLM-L12-v2
```

It prints recall@k / precision@k for **flat** vs **hierarchical** retrieval (same
model + chunks) and a per-dataset comparison to the paper.

**3. To use `openai:text-embedding-3-large`**, add your OpenAI key to `.env`:

```bash
# in .env  (gitignored — never commit a real key)
OPENAI_API_KEY=sk-...your key...
# optional, only if routing through a proxy/compatible endpoint:
# OPENAI_BASE_URL=https://api.openai.com/v1
```

The script reads it via `python-dotenv`. The mini split costs ~\$0.50 in
embeddings; without a key, use `--model intfloat/e5-large-v2` (no key needed).

---

## Tests

```bash
pytest tests/                                          # full active suite (green, no services needed)
pytest tests/unit/test_construction_pipeline_smoke.py  # imports + blind planner (the P0 smoke)
```

The smoke test guarantees the runner imports (every benchmark module loads) and
that `SPQueryPlanner` classifies + extracts structure from the question text
alone — no Neo4j or LLM required. Brazilian-era tests that need a Brazilian DB
live under `legacy/tests/`.

---

## Layout (active path)

```
app_construction.py                      ← Streamlit app (Query + Benchmark Explorer tabs)
src/benchmark/sp_query_planner.py        ← blind intent classifier (route + extract)
src/benchmark/sp_retriever.py            ← SPHybridRetriever (Cypher routes + trace)
src/benchmark/sp_hierarchical_system.py  ← embedding hierarchical descent
src/ingestion/sp_graph_loader.py         ← .mmd → Neo4j (LRMoo schema)
src/benchmark_gen/                        ← synthetic-benchmark generator + judge
scripts/ingest_construction_corpus.py    ← one-command ingest
scripts/evaluate_synthetic_benchmark.py  ← benchmark runner
data/benchmark_synth/                     ← the СП benchmark (rows, change specs, results)
docker/neo4j-construction/                ← Neo4j compose (port 7688)
legacy/                                   ← the prior Brazilian version (reference only)
```

Some `src/` modules are Brazilian-era and only kept because Russian classes
subclass them; they are not exercised by the active pipeline (see
[`legacy/README.md`](legacy/README.md)).

---

## Limitations

- **Single corpus / language** (Russian СП). Results may reflect this corpus's
  amendment density and schema, not a universal property of Graph RAG.
- **No held-out HP split**: retrieval thresholds were chosen by reasoning + an
  answerability audit, not a frozen dev/test split.
- **Same-family judge**: generation and the benchmark judge both use Qwen; a
  deterministic lexical guard mitigates one failure mode but a cross-family
  judge arm is future work.
- **Synthetic amendments**: the version-aware benchmark uses generated edits
  (with a leakage guard), not a fully expert-curated set.

---

## License

MIT — see [`LICENSE`](LICENSE).
