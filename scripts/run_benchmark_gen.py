"""Generate the synthetic benchmark.

Wires together the Manager + 6 agents + Neo4j corpus sampling.

Usage:
    .venv/bin/python3 scripts/run_benchmark_gen.py --total 100
    .venv/bin/python3 scripts/run_benchmark_gen.py --total 10 --dry-run
    .venv/bin/python3 scripts/run_benchmark_gen.py --anchor-only

Output:
    data/benchmark_synth/benchmark_rows.jsonl
    data/benchmark_synth/change_specs/*.json
    data/benchmark_synth/synthetic_docs/*.md
    data/benchmark_synth/state.json
    data/benchmark_synth/real_anchor_rows.jsonl  (with --anchor-only)
"""
from __future__ import annotations
import argparse
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

if "streamlit" not in sys.modules:
    _fake = types.ModuleType("streamlit")

    def _pt(*a, **kw):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f
    _fake.cache_data = _fake.cache_resource = _pt
    _fake.set_page_config = lambda *a, **kw: None
    sys.modules["streamlit"] = _fake

from src.benchmark_gen.config import (
    DATA_DIR, MIN_BENCHMARK_SIZE, QUESTION_TYPE_TARGETS,
    CHANGE_TYPE_TARGETS, target_count_for_type, REAL_ANCHOR_PATH,
)  # noqa: E402
from src.benchmark_gen.manager import Manager  # noqa: E402
from src.benchmark_gen.agents.editor import EditorAgent  # noqa: E402
from src.benchmark_gen.agents.drafter import DrafterAgent  # noqa: E402
from src.benchmark_gen.agents.questioner import QuestionerAgent  # noqa: E402
from src.benchmark_gen.agents.validator import ValidatorAgent  # noqa: E402
from src.benchmark_gen.agents.annotator import AnnotatorAgent  # noqa: E402
from src.benchmark_gen.agents.sanity_checker import SanityCheckerAgent  # noqa: E402
import app_construction as app  # noqa: E402


def sample_clauses(scope: list[str], k: int = 8) -> list[dict]:
    """Pull k random real clauses from the corpus for the Editor to choose from."""
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "construction123")))
    out = []
    with drv.session() as s:
        # Schema: Norm-[:HAS_COMPONENT]->Component-[:HAS_VERSION]->CTV-[:EXPRESSED_IN]->CLV-[:HAS_TEXT]->TextUnit
        # CTV.is_active (bool), TextUnit.full_text
        q = """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)-[:HAS_VERSION]->(v:CTV)
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE n.norm_id IN $scope AND v.is_active = true
          AND size(t.full_text) > 80 AND size(t.full_text) < 600
        WITH n, c, t, rand() AS r ORDER BY r LIMIT $k
        RETURN n.norm_id   AS norm_id,
               c.local_id  AS local_id,
               t.full_text AS text
        """
        for r in s.run(q, scope=scope, k=k):
            out.append(dict(r))
    drv.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--total", type=int, default=MIN_BENCHMARK_SIZE)
    ap.add_argument("--dry-run", action="store_true",
                     help="Print plan but do not call LLMs.")
    ap.add_argument("--anchor-only", action="store_true",
                     help="Only build the real-data anchor file (no synthesis).")
    args = ap.parse_args()

    if args.anchor_only:
        from src.benchmark_gen.anchor import build_anchor_rows
        rows = build_anchor_rows()
        REAL_ANCHOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REAL_ANCHOR_PATH.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(r.model_dump_json() + "\n")
        print(f"✓ wrote {len(rows)} anchor rows to {REAL_ANCHOR_PATH}")
        return 0

    norms = app.list_norms(include_external=False)
    scope = [n["norm_id"] for n in norms]
    print(f"Corpus scope: {len(scope)} norms")

    per_type = {qt: target_count_for_type(qt, args.total)
                 for qt in QUESTION_TYPE_TARGETS}
    change_type_pool = list(CHANGE_TYPE_TARGETS.keys())

    print("Target per question_type:")
    for qt, n in per_type.items():
        print(f"  {qt:18s} {n}")

    if args.dry_run:
        print("\n(dry-run; not calling LLMs)")
        return 0

    mgr = Manager(
        editor=EditorAgent(), drafter=DrafterAgent(),
        questioner=QuestionerAgent(), validator=ValidatorAgent(),
        annotator=AnnotatorAgent(), sanity_checker=SanityCheckerAgent(),
        output_dir=DATA_DIR,
        # The synthetic v2 doesn't exist in Neo4j by construction (we don't
        # ingest the synthetic Изм files). So we record sanity-rank in the
        # row notes but don't reject rows on unreachable gold.
        require_sanity_reachable=False,
    )
    n = mgr.run_until_targets_met(
        real_clauses_fn=lambda: sample_clauses(scope, k=8),
        corpus_scope=scope,
        per_type_targets=per_type,
        change_type_pool=change_type_pool,
        max_attempts=args.total * 3,
    )
    print(f"\n✓ produced {n} benchmark rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
