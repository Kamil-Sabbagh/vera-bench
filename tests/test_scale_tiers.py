"""Integrity checks for the scale-tier / effective-corpus-size experiment (paper §7.1, fig8).

These lock in the invariants the figure and the §7 argument depend on:
  * structured selection is EXACT and CORPUS-INVARIANT -> recall == 1.0 at every tier;
  * structured query-time cost is 0; full-context cost equals the corpus and GROWS with scale;
  * flat retrieval uses a bounded (fixed-k) budget -> cost stays ~flat, not corpus-sized;
  * tier sizes and the full-context cost curve are monotone increasing.
Run: pytest tests/test_scale_tiers.py
"""
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
ART = DATA / "sat_scale_tiers.json"
ORDER = ["S", "M", "L", "XL"]


def _load():
    if not ART.exists():
        pytest.skip("sat_scale_tiers.json not built (run scripts/sat_scale_tiers.py)")
    return json.loads(ART.read_text())


def test_artifact_shape():
    d = _load()
    for k in ("tiers", "recall", "cost_tokens", "tier_tokens", "effective_corpus_size", "tau"):
        assert k in d, f"missing key {k}"
    flat = [s for s in d["recall"] if s.startswith("flat@")]
    assert flat, "no flat@k system present"
    assert "structured" in d["recall"] and "full-context" in d["cost_tokens"]


def test_structured_is_exact_and_corpus_invariant():
    d = _load()
    for t in d["tiers"]:
        assert d["recall"]["structured"][t] == 1.0, \
            f"structured recall must be exact (1.0) at tier {t}, got {d['recall']['structured'][t]}"
        assert d["cost_tokens"]["structured"][t] == 0, "structured has 0 query-time LLM tokens"


def test_flat_budget_is_bounded_and_no_better_than_structured():
    d = _load()
    flat = [s for s in d["recall"] if s.startswith("flat@")][0]
    for t in d["tiers"]:
        r = d["recall"][flat][t]
        assert 0.0 <= r <= 1.0
        assert r <= d["recall"]["structured"][t] + 1e-9, "flat recall cannot exceed exact selection"
        # fixed-k budget: cost must be tiny vs the corpus (not corpus-sized)
        assert d["cost_tokens"][flat][t] < 5000, f"flat@k cost unexpectedly large at {t}"


def test_full_context_cost_grows_with_corpus():
    d = _load()
    tiers = [t for t in ORDER if t in d["tiers"]]
    toks = [d["tier_tokens"][t] for t in tiers]
    fc = [d["cost_tokens"]["full-context"][t] for t in tiers]
    assert toks == sorted(toks) and len(set(toks)) == len(toks), "tier sizes must strictly increase"
    assert fc == sorted(fc), "full-context query-time cost must grow with corpus size"
    if len(tiers) >= 2:
        flat = [s for s in d["cost_tokens"] if s.startswith("flat@")][0]
        assert fc[-1] > 10 * d["cost_tokens"][flat][tiers[-1]], \
            "full-context must be far costlier than fixed-budget retrieval at the largest tier"


def test_effective_corpus_size_reported():
    d = _load()
    tiers = [t for t in ORDER if t in d["tiers"]]
    # structured is above the tau floor everywhere -> its ECS is the largest tested corpus
    assert d["effective_corpus_size"]["structured"] == d["tier_tokens"][tiers[-1]]


def _fc_recall(d):
    """full-context accuracy line, or None if the (gated) reader run is not present in this build."""
    fc = d.get("recall", {}).get("full-context", {})
    return fc if fc.get("S") is not None else None


def test_full_context_accuracy_line_measured():
    """The gated reader line (Qwen3-235B, §7.1): degrades with scale, locked out at L, and the prose
    numbers 81%/40% match the artifact (int-truncation convention, matching the script's printout)."""
    d = _load()
    fc = _fc_recall(d)
    if fc is None:
        pytest.skip("full-context reader line not in this build (run scripts/sat_reader_line.py)")
    assert fc.get("M") is not None, "M tier must be measured (fits the 160K window)"
    assert "L" in d.get("locked_out", []) and fc.get("L") is None, "L (~902K) must be locked out"
    assert fc["S"] > fc["M"], "full-context reader must DEGRADE as the corpus grows (lost-in-the-middle)"
    assert int(100 * fc["S"]) == 80 and int(100 * fc["M"]) == 40, "prose 80%/40% must match the artifact (same-sample 2026-08 re-collection)"
    # effective corpus size: only the smallest tier stays above tau -> ECS == S tokens
    assert d["effective_corpus_size"]["full-context"] == d["tier_tokens"]["S"]


def test_full_context_beaten_by_retrieval_at_M():
    """§7.1 claim: at M the fixed-budget k=5 retriever beats the full-context reader."""
    d = _load()
    fc = _fc_recall(d)
    if fc is None:
        pytest.skip("full-context reader line not in this build")
    flat = [s for s in d["recall"] if s.startswith("flat@")][0]
    assert d["recall"][flat]["M"] > fc["M"], "bounded retrieval should beat full-context at the M tier"


def test_fig8_exists():
    assert (REPO / "docs" / "figures" / "fig8_scale.png").exists(), \
        "fig8_scale.png missing (run scripts/make_paper_figures.py)"
