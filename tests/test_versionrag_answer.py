"""Integrity checks for the answer-level VersionRAG probe (paper §6.2, §8).

VersionRAG's *full native pipeline* — retrieved content fed to its own generator, which reconstructs the
point-in-time text from the change log — is its intended, version-aware use and the fairest evaluation.
Run on a 9-game subset (indexing is stochastic, so per-game numbers vary). Locks in:
  * structured selection is exact (1.0);
  * the reconstruction pipeline is LOSSY: answer accuracy is no higher than retrieval recall on the subset,
    and far below exact selection (the negative result holds even for the specialist's own generator);
  * the paper cites the answer-level OVERALL number + n.
Run: pytest tests/test_versionrag_answer.py
"""
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "games_bench" / "data" / "sat_versionrag_answer.json"


def _load():
    if not ART.exists():
        pytest.skip("sat_versionrag_answer.json not built (run scripts/sat_versionrag_eval.py --out ...; needs Neo4j+Milvus)")
    return json.loads(ART.read_text())


def _ov(d, s):
    return d["table"][s]["OVERALL"]


def test_shape():
    d = _load()
    for s in ("VersionRAG", "VersionRAG-answer", "structured"):
        assert s in d["table"] and _ov(d, s)[0] is not None
    assert "full_pipeline_answer" in d["metric"]


def test_structured_exact():
    assert _ov(_load(), "structured")[0] == 1.0


def test_answer_pipeline_is_lossy_and_trails_structured():
    d = _load()
    ans = _ov(d, "VersionRAG-answer")[0]
    retr = _ov(d, "VersionRAG")[0]
    struct = _ov(d, "structured")[0]
    assert 0.0 < ans < struct, "VersionRAG-answer must trail exact selection"
    # reconstruction is lossy: the full pipeline is no better than raw retrieval recall on the same subset
    assert ans <= retr + 1e-9, "answer-level should not exceed retrieval recall (reconstruction is lossy)"


def test_paper_cites_answer_level():
    d = _load()
    ans_pct, n = int(100 * _ov(d, "VersionRAG-answer")[0]), _ov(d, "VersionRAG-answer")[1]
    paper = (REPO / "docs" / "PAPER_DRAFT.md").read_text()
    assert f"**{ans_pct}%**" in paper, f"paper must cite the answer-level OVERALL ({ans_pct}%)"
    assert f"n = {n}" in paper, f"paper must cite the answer-level n (n = {n})"
