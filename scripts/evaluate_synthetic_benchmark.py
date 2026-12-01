"""Run real TAPIR (PPR+MDL) + differentiated baselines + judge over the
synthetic benchmark.

All three systems read from the SAME NetworkX graph cache built by
scripts/build_sp_networkx_cache.py (dataset='sp_construction'). This makes
the comparison fair: same underlying corpus + synthetic v2 ingests.

Reads:  data/benchmark_synth/benchmark_rows.jsonl
         data/benchmark_synth/real_anchor_rows.jsonl
         data/graphs/sp_construction_graph.pkl (+ _embeddings.npz)
Writes: data/benchmark_synth/results/<system>_<split>.json

Systems:
  - tapir         : the REAL PPRMDLSystem (PPR α=0.85 + MDL pruner +
                    SentenceTransformer SeedSelector) — version-aware via
                    SUPERSEDES traversal, temporal_filtering=True
  - dense_rag     : keyword/embedding match over ALL EntityVersions
                    (active + superseded) — naive, no temporal awareness
  - latest_only   : keyword/embedding match restricted to is_active=true
                    EntityVersions — temporally aware but no PPR

Usage:
    .venv/bin/python3 scripts/evaluate_synthetic_benchmark.py --systems tapir,dense_rag --split synth
    .venv/bin/python3 scripts/evaluate_synthetic_benchmark.py --split anchor
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# (no streamlit stub needed — we no longer import app_construction)

from src.benchmark_gen.schemas import BenchmarkRow  # noqa: E402
from src.benchmark_gen.judge import SyntheticBenchJudge  # noqa: E402
from src.benchmark_gen.config import (
    BENCHMARK_ROWS_PATH, REAL_ANCHOR_PATH, RESULTS_DIR,
)  # noqa: E402
from src.llm_client import call_llm  # noqa: E402
import numpy as np  # noqa: E402

# Hierarchical-descent TAPIR (per design doc 2026-05-22)
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")
os.environ.setdefault("NEO4J_PASSWORD", "construction123")
from src.benchmark.sp_hierarchical_system import (  # noqa: E402
    SPHierarchicalRetriever, NOT_IN_CORPUS,
)
# Syntactical-track planner + Cypher retriever (mirror of Brazilian flow)
from src.benchmark.sp_query_planner import SPQueryPlanner  # noqa: E402
from src.benchmark.sp_retriever import SPHybridRetriever  # noqa: E402


def _pretty_norm(norm_id: str) -> str:
    """sp_54_13330_2022 → 'СП 54.13330.2022'; izm1_k_sp_54 → 'Изм. № 1 к СП 54'."""
    if not norm_id:
        return "?"
    s = norm_id.lower()
    if s.startswith("sp_"):
        return "СП " + ".".join(s.split("_")[1:])
    if s.startswith("izm"):
        m = s.split("_")
        if len(m) >= 4 and m[1] == "k" and m[2] == "sp":
            return f"Изм. № {m[0][3:] or '?'} к СП " + ".".join(m[3:])
    return norm_id


def _articulate_rows(question: str, rows: list[dict], *, wants_diff: bool = False) -> str:
    """Compose final Russian answer from retrieved rows.

    Each row: {norm_id, comp_local_id, text, prev_text?, prev_version_label?}

    When wants_diff and a row carries prev_text, the current AND previous
    versions are both shown so the LLM can state the change (old→new).
    """
    if not rows:
        return NOT_IN_CORPUS

    def _fmt(r: dict) -> str:
        head = (f"[{_pretty_norm(r.get('norm_id',''))} · пункт "
                f"{r.get('comp_local_id','?')}]")
        cur = f"{head} {r.get('text','')[:400]}"
        if wants_diff and (r.get("prev_text") or "").strip():
            lbl = r.get("prev_version_label") or "предыдущая редакция"
            cur += (f"\n  ↳ ДЕЙСТВУЮЩАЯ редакция (см. выше). "
                    f"{lbl.upper()}: {r['prev_text'][:400]}")
        return cur

    block = "\n\n".join(_fmt(r) for r in rows)
    sys_p = ("Вы — специалист по российским СП. Отвечайте ТОЛЬКО на основе "
             "предоставленных пунктов. ОБЯЗАТЕЛЬНО указывайте источник в "
             "формате [СП X.Y.Z · пункт N] — берите его ДОСЛОВНО из "
             "заголовка [...] извлечённого пункта. "
             "НЕ ограничивайтесь номером пункта: изложите ПО СУЩЕСТВУ, что "
             "именно установлено в этом пункте (ключевой факт/значение/требование "
             "из текста), а не только то, где он находится. Не повторяйте вопрос "
             "вместо ответа. Если же в предоставленных пунктах ответа НЕТ — прямо "
             "скажите, что в корпусе этого нет, и не выдумывайте.")
    if wants_diff:
        sys_p += (" Вопрос требует СРАВНЕНИЯ с предыдущей редакцией. Для пунктов, "
                  "где приведены ДЕЙСТВУЮЩАЯ и ПРЕДЫДУЩАЯ редакции, ЯВНО укажите, "
                  "что именно изменилось (старое значение → новое значение).")
    return call_llm(
        f"ВОПРОС:\n{question}\n\nИЗВЛЕЧЁННЫЕ ПУНКТЫ:\n{block}\n\n"
        "Дайте чёткий ответ на русском с корректными ссылками.",
        system_prompt=sys_p, max_tokens=600, temperature=0.0, model_key="qwen_8b",
    ).strip()


# ──────────────────────────────────────────────────────────────────────────────
# Flat-leaf shared loader (used by Dense RAG + Latest-only baselines)
# ──────────────────────────────────────────────────────────────────────────────

class _LeafIndex:
    """Loads the per-leaf embeddings + metadata from the hierarchical npz.

    The 'all-leaves' shape used by baselines: every active leaf in the corpus.
    For Dense RAG we ALSO need superseded leaves — that data is in the
    networkx graph cache (sp_construction_graph.pkl).
    """
    _active = None      # (texts, embs, comp_local_ids, norm_ids)
    _all    = None      # includes superseded
    _model  = None

    @classmethod
    def _ensure_model(cls):
        if cls._model is None:
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    @classmethod
    def active(cls):
        if cls._active is not None:
            return cls._active
        cls._ensure_model()
        from pathlib import Path as _P
        data = np.load(_P(__file__).resolve().parent.parent
                       / "data/graphs/sp_construction_hier_embeddings.npz",
                       allow_pickle=True)
        norm_ids   = list(data["norm_ids"])
        leaf_norm_ix = data["leaf_norm_ix"]
        cls._active = {
            "comp_local": list(data["leaf_comp_local"]),
            "norms":      [norm_ids[int(i)] for i in leaf_norm_ix],
            "embs":       data["leaf_embs"].astype(np.float32),
            "ev_ids":     list(data["leaf_ev_ids"]),
        }
        return cls._active

    @classmethod
    def all_versions(cls):
        """Active + superseded leaves from the networkx cache. Used by
        the Dense RAG baseline so it can return superseded text and get
        caught by the wrong:outdated trap."""
        if cls._all is not None:
            return cls._all
        cls._ensure_model()
        from src.ingestion.graph_cache import GraphCache
        gc = GraphCache().load("sp_construction")
        graph, node_ids, embs = gc
        rows = []
        emb_list = []
        for i, nid in enumerate(node_ids):
            nd = graph.nodes[nid]
            if nd.get("node_type") != "EntityVersion":
                continue
            rows.append({
                "comp_local": nd.get("entity_id", "?"),
                "norm":       nd.get("doc_id", ""),
                "text":       nd.get("text", ""),
                "is_active":  nd.get("is_active", True),
            })
            emb_list.append(embs[i])
        cls._all = {
            "rows": rows,
            "embs": np.stack(emb_list).astype(np.float32),
        }
        return cls._all


# ──────────────────────────────────────────────────────────────────────────────
# Systems
# ──────────────────────────────────────────────────────────────────────────────

_tapir_hier    = SPHierarchicalRetriever()
_tapir_planner = SPQueryPlanner()
_tapir_hybrid  = SPHybridRetriever(hierarchical=_tapir_hier)


def _system_tapir(question: str, scope: list[str]) -> str:
    """REAL TAPIR — mirrors the Brazilian flow (planner → hybrid retriever).

    For questions with structural references (norm name, clause id,
    version/date, amendment number) → SPHybridRetriever runs direct
    Cypher (POINT_IN_TIME / PROVENANCE / HYBRID). Deterministic, single
    round-trip, schema-anchored to is_active=true.

    For purely topical questions → falls through to SPHierarchicalRetriever
    (Norm → Section → Leaf cosine descent, with hard threshold refusal).
    """
    plan = _tapir_planner.plan(question)
    retrieved = _tapir_hybrid.retrieve(plan, top_k=10)
    if not retrieved:
        return NOT_IN_CORPUS
    rows = [{
        "norm_id":       r.norm_id,
        "comp_local_id": r.comp_local_id,
        "text":          r.text,
        "prev_text":     r.prev_text,
        "prev_version_label": r.prev_version_label,
    } for r in retrieved]
    return _articulate_rows(question, rows, wants_diff=plan.wants_diff)


def _system_dense_rag(question: str, scope: list[str]) -> str:
    """Naive baseline: flat cosine top-k over ALL leaf versions
    (active + superseded). No hierarchy, no version filter."""
    _LeafIndex._ensure_model()
    data = _LeafIndex.all_versions()
    qv = _LeafIndex._model.encode([question], convert_to_numpy=True,
                                    normalize_embeddings=True)[0]
    scores = data["embs"] @ qv
    order = np.argsort(-scores)[:6]
    rows = [{
        "norm_id":       data["rows"][int(i)]["norm"],
        "comp_local_id": data["rows"][int(i)]["comp_local"],
        "text":          data["rows"][int(i)]["text"],
    } for i in order]
    return _articulate_rows(question, rows)


def _system_latest_only(question: str, scope: list[str]) -> str:
    """Mid baseline: flat cosine top-k over active-only leaves. Has
    version awareness (no superseded versions) but no hierarchy."""
    _LeafIndex._ensure_model()
    data = _LeafIndex.active()
    qv = _LeafIndex._model.encode([question], convert_to_numpy=True,
                                    normalize_embeddings=True)[0]
    scores = data["embs"] @ qv
    order = np.argsort(-scores)[:6]
    # We need the text — pull from TAPIR's leaf-text cache (built lazily)
    _tapir_hier._ensure_loaded()
    if not hasattr(_tapir_hier, "_leaf_text_cache"):
        _tapir_hier._populate_leaf_text_cache()
    rows = [{
        "norm_id":       data["norms"][int(i)],
        "comp_local_id": data["comp_local"][int(i)],
        "text":          _tapir_hier._leaf_text_cache.get(data["ev_ids"][int(i)], ""),
    } for i in order]
    return _articulate_rows(question, rows)


SYSTEMS = {
    "tapir": _system_tapir,
    "dense_rag": _system_dense_rag,
    "latest_only": _system_latest_only,
}


def load_rows(path: Path) -> list[BenchmarkRow]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(BenchmarkRow.model_validate_json(ln))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="tapir,dense_rag,latest_only")
    # NOTE: the real-data 'anchor' split was REMOVED (see docs / Story tab).
    # The only Изм in this corpus target СП 54.13330.2016, which is not loaded;
    # layering them onto the 2022 re-issue produced invalid cross-edition data.
    # The corpus has no genuine same-edition amendment chain, so there is no
    # honest real-data anchor. Default + only supported split is 'synth'.
    ap.add_argument("--split", choices=("synth",), default="synth")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in systems:
        if s not in SYSTEMS:
            print(f"unknown system: {s}", file=sys.stderr)
            return 1

    splits = [args.split]
    judge = SyntheticBenchJudge()
    scope = []  # unused — systems read from shared graph cache directly
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _tapir_hier._ensure_loaded()
    print(f"Hierarchical index: {len(_tapir_hier.norm_ids)} norms, "
          f"{len(_tapir_hier.section_ids)} sections, "
          f"{len(_tapir_hier.leaf_ev_ids)} active leaves")

    for split in splits:
        path = BENCHMARK_ROWS_PATH   # only synth split supported
        rows = load_rows(path)
        if args.limit:
            rows = rows[:args.limit]
        print(f"\n=== Split: {split} ({len(rows)} rows) ===")
        for sysname in systems:
            sysfn = SYSTEMS[sysname]
            results = []
            for i, row in enumerate(rows, 1):
                t0 = time.time()
                try:
                    answer = sysfn(row.question, scope)
                except Exception as e:
                    answer = f"(system error: {e})"
                t_sys = time.time() - t0
                judged = judge.score(row=row, system_answer=answer)
                print(f"  [{i}/{len(rows)}] {sysname} {row.question_type[:6]} "
                      f"score={judged['score']:.2f} ({t_sys:.1f}s)")
                results.append({
                    "row_id": row.row_id, "system": sysname,
                    "answer": answer[:600], "score": judged["score"],
                    "raw_score": judged["raw_score"],
                    "reason": judged["reason"], "latency_s": round(t_sys, 2),
                    "question_type": row.question_type,
                })
            out = RESULTS_DIR / f"{sysname}_{split}.json"
            out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
            print(f"  ✓ wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
