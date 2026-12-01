"""Integrity checks for the native HippoRAG run on VERA-Bench (paper §5, §6.2).

Locks in the claims the paper's HippoRAG paragraph depends on:
  * structured selection is exact and version-aware (1.0 on both metrics);
  * WITH a shared version resolver, HippoRAG's graph retrieval ~ties dense and is >= lexical BM25
    (graph structure adds no retrieval capability over dense);
  * AS-PUBLISHED (version-blind), HippoRAG collapses far below the version-aware structured index
    (the differentiator is version-awareness, not structure);
  * the paper cites the OVERALL numbers that the artifact reports.
Run: pytest tests/test_hipporag.py
"""
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "games_bench" / "data" / "sat_hipporag.json"


def _load():
    if not ART.exists():
        pytest.skip("sat_hipporag.json not built (run scripts/sat_hipporag_eval.py)")
    return json.loads(ART.read_text())


def _ov(d, key, sys):
    return d[key][sys]["OVERALL"]["acc"]


def test_artifact_shape():
    d = _load()
    for k in ("recall_version_aware", "recall_version_blind", "hipporag", "systems"):
        assert k in d, f"missing {k}"
    assert d["hipporag"]["llm"] == "gpt-4o-mini"
    for s in ("HippoRAG", "dense flat@5", "BM25 @5", "structured"):
        assert s in d["recall_version_aware"]


def test_structured_is_exact_both_metrics():
    d = _load()
    assert _ov(d, "recall_version_aware", "structured") == 1.0
    assert _ov(d, "recall_version_blind", "structured") == 1.0


def test_hipporag_ties_dense_and_beats_bm25_on_retrieval():
    d = _load()
    hippo = _ov(d, "recall_version_aware", "HippoRAG")
    dense = _ov(d, "recall_version_aware", "dense flat@5")
    bm25 = _ov(d, "recall_version_aware", "BM25 @5")
    assert abs(hippo - dense) <= 0.10, f"HippoRAG ({hippo}) should ~tie dense ({dense}) on retrieval"
    assert hippo >= bm25, "graph retrieval should be >= lexical BM25 overall"


def test_version_blindness_is_the_differentiator():
    d = _load()
    hippo_blind = _ov(d, "recall_version_blind", "HippoRAG")
    hippo_aware = _ov(d, "recall_version_aware", "HippoRAG")
    struct_blind = _ov(d, "recall_version_blind", "structured")
    assert hippo_blind < hippo_aware, "the version resolver must help HippoRAG"
    assert hippo_blind < struct_blind - 0.3, \
        "as-published HippoRAG must collapse far below the version-aware structured index"


def test_paper_cites_hipporag_overall():
    d = _load()
    aware = int(100 * _ov(d, "recall_version_aware", "HippoRAG"))
    blind = int(100 * _ov(d, "recall_version_blind", "HippoRAG"))
    paper = (REPO / "docs" / "PAPER_DRAFT.md").read_text()
    assert f"**{aware}% [" in paper, f"paper §6.2 must cite HippoRAG version-aware OVERALL ({aware}%)"
    assert f"**{blind}% [" in paper, f"paper §6.2 must cite HippoRAG version-blind OVERALL ({blind}%)"
