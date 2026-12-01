"""Integrity checks for the native VersionRAG run on VERA-Bench (paper §5, §6.2, §8).

VersionRAG is the published *version-aware* specialist, run natively (Neo4j + Milvus), scored by the
same audited version-discriminative scorer as every other system. Locks in:
  * structured selection is exact (1.0);
  * VersionRAG trails the structured index (the negative result extends to a version-aware specialist);
  * the paper cites the OVERALL number + n the artifact reports.
Run: pytest tests/test_versionrag.py
"""
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "games_bench" / "data" / "sat_versionrag.json"


def _load():
    if not ART.exists():
        pytest.skip("sat_versionrag.json not built (run scripts/sat_versionrag_eval.py; needs Neo4j+Milvus)")
    return json.loads(ART.read_text())


def _ov(d, sys):
    return d["table"][sys]["OVERALL"]


def test_artifact_shape():
    d = _load()
    assert d["metric"] == "answer_recall_audited_version_discriminative"
    assert "ok2" in d["scorer"]
    for s in ("VersionRAG", "structured"):
        assert s in d["table"] and d["table"][s]["OVERALL"][0] is not None


def test_structured_is_exact():
    d = _load()
    assert _ov(d, "structured")[0] == 1.0


def test_versionrag_trails_structured():
    d = _load()
    vr, struct = _ov(d, "VersionRAG")[0], _ov(d, "structured")[0]
    assert 0.0 < vr < struct, f"VersionRAG ({vr}) should trail the exact structured index ({struct})"


def test_paper_cites_versionrag_overall():
    d = _load()
    acc, n = _ov(d, "VersionRAG")
    pct = int(100 * acc)
    paper = (REPO / "docs" / "PAPER_DRAFT.md").read_text()
    assert f"**{pct}% (n = {n})**" in paper or f"{pct}% (n = {n})" in paper, \
        f"paper §6.2 must cite VersionRAG OVERALL ({pct}%, n={n})"
