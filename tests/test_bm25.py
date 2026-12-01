"""Integrity checks for the BM25 lexical baseline (paper §5, §6.2).

Locks in the invariants the paper's BM25 argument depends on:
  * the artifact has the expected shape and BM25 params;
  * BM25@5 >= BM25@1 overall (more budget never hurts recall);
  * BM25 is a *weaker* fair baseline than dense flat@5 overall (the discrimination claim);
  * the paper's cited OVERALL BM25 recall matches the artifact (doc-vs-artifact discipline).
Run: pytest tests/test_bm25.py
"""
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
ART = DATA / "sat_bm25.json"
FAIR = DATA / "sat_fair_rag.pergame.json"


def _load():
    if not ART.exists():
        pytest.skip("sat_bm25.json not built (run scripts/sat_bm25_eval.py)")
    return json.loads(ART.read_text())


def test_artifact_shape():
    d = _load()
    assert d["metric"] == "L1_recall_in_context"
    assert d["bm25"] == {"k1": 1.5, "b": 0.75}
    assert "bm25@1" in d["table"] and "bm25@5" in d["table"]
    assert d["table"]["bm25@5"]["OVERALL"]["acc"] is not None


def test_more_budget_never_hurts_recall():
    d = _load()
    assert d["table"]["bm25@5"]["OVERALL"]["acc"] >= d["table"]["bm25@1"]["OVERALL"]["acc"]


def test_bm25_is_weaker_than_dense_overall():
    d = _load()
    if not FAIR.exists():
        pytest.skip("sat_fair_rag.pergame.json not present for comparison")
    dense = json.loads(FAIR.read_text())["L1"]["sim@5"]["OVERALL"]["acc"]
    bm25 = d["table"]["bm25@5"]["OVERALL"]["acc"]
    assert bm25 < dense, f"BM25 overall ({bm25}) should be weaker than dense flat@5 ({dense})"


def test_paper_cites_bm25_overall():
    d = _load()
    # harnesses (sat_fair_rag_eval / sat_bm25_eval) display percentages with int() truncation;
    # the paper follows that convention throughout, so validate against it.
    overall = int(100 * d["table"]["bm25@5"]["OVERALL"]["acc"])
    paper = (REPO / "docs" / "PAPER_DRAFT.md").read_text()
    assert f"OVERALL recall **{overall}%" in paper, \
        f"paper §6.2 BM25 OVERALL recall must match artifact ({overall}%)"
