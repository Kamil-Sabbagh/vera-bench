"""Integrity checks for the multi-reader, full-36-game L2 answer-accuracy equivalence study (paper §6.2).

These lock the load-bearing claims to the `sat_multireader_l2` artifact (int-truncation convention,
matching the script printout and the prose). Cited numbers come from the artifact's `corrected_bootstrap`
block (audit F4: the as-released bootstrap collapsed resample multiplicity and was anti-conservative; the
released blocks are preserved in the artifact for the record):
  * a demonstrated TOST equivalence (90% CI of structured-minus-fair within +-delta), pooled and per reader
    (holds under both the released and the corrected bootstrap);
  * pooled 73% (fair flat@5) vs 77% (structured), diff +3% [corrected 90% CI +2, +6];
  * the residual structured edge is LOCALIZED to cross_ref / temporal_multi_hop, not a broad capability gap.
Run: pytest tests/test_multireader_l2.py
"""
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "games_bench" / "data" / "sat_multireader_l2.json"


def _load():
    if not ART.exists():
        pytest.skip("sat_multireader_l2.json not built (run scripts/sat_multireader_l2.py)")
    return json.loads(ART.read_text())


def test_shape_and_readers():
    # schema of the clean 2026-08 re-collection: per-category lives ONLY in the
    # corrected_bootstrap block; rows carry (reader, system, gid, cat, hit, qid, answer)
    # including flagged error rows (supervisor review minor #3).
    d = _load()
    for k in ("readers", "delta", "per_reader", "pooled", "rows", "corrected_bootstrap"):
        assert k in d, f"missing key {k}"
    assert len(d["readers"]) >= 2, "multi-reader study needs >= 2 independent readers"
    for k in ("note", "pooled", "per_reader", "per_category_pooled"):
        assert k in d["corrected_bootstrap"], f"corrected_bootstrap missing key {k}"


def test_equivalence_holds_pooled_and_per_reader():
    d = _load()
    delta = d["delta"]
    cb = d["corrected_bootstrap"]
    checks = ([("pooled(released)", d["pooled"]), ("pooled(corrected)", cb["pooled"])]
              + [(f"{r}(released)", d["per_reader"][r]["equivalence"]) for r in d["readers"]]
              + [(f"{r}(corrected)", cb["per_reader"][r]) for r in d["readers"]])
    for name, blk in checks:
        lo, hi = blk["diff90ci"]
        assert -delta <= lo and hi <= delta, f"{name}: 90% CI {blk['diff90ci']} not within +-{delta}"
        assert blk["equivalent_at_delta"] is True, f"{name}: equivalence flag must be True"


def test_pooled_prose_numbers():
    """Paper §4.3: pooled fair 0.700 vs structured 0.736, +3.6 points, 90% CI [+1.4, +5.7]
    (clean 2026-08 two-reader re-collection; corrected multiplicity-preserving bootstrap)."""
    p = _load()["corrected_bootstrap"]["pooled"]
    assert int(100 * p["fair"]) == 70 and int(100 * p["structured"]) == 73
    assert int(100 * p["diff"]) == 3
    assert [int(100 * p["diff90ci"][0]), int(100 * p["diff90ci"][1])] == [1, 5]
    assert p["tost_margin_sensitivity"] == {"pm10": True, "pm5": False, "pm2": False}


def test_ci_excludes_zero_small_but_detectable():
    """At this power the small structured edge is detectable (CI excludes 0) yet still within the margin.
    Checked on the corrected (multiplicity-preserving) bootstrap — the cited one."""
    d = _load()
    p = d["corrected_bootstrap"]["pooled"]
    assert p["diff90ci"][0] > 0, "CI should exclude 0 (a small edge is detectable at n~290/cell)"
    assert p["diff"] < d["delta"], "the detectable edge must still be smaller than the equivalence margin"


def test_residual_localized_to_reference_following():
    """Paper §4.3/§7: the structured edge is confined to cross_ref (+23.6 in the clean
    re-collection); every other category sits within ~4 points — localized retrieval,
    not a broad capability gap."""
    pc = _load()["corrected_bootstrap"]["per_category_pooled"]
    assert int(100 * pc["cross_ref"]["diff"]) == 23
    for c in ("as_of_multi", "change_multi", "stop_early", "temporal_cross_ref", "temporal_multi_hop"):
        assert abs(100 * pc[c]["diff"]) <= 4, f"{c} should be within ~4 points, got {100*pc[c]['diff']:.1f}"


def test_readers_agree():
    """Both readers should land close on both systems (a stable, replicated result)."""
    d = _load()
    fs = [d["per_reader"][r]["fair (flat@5)"]["acc"] for r in d["readers"]]
    ss = [d["per_reader"][r]["structured"]["acc"] for r in d["readers"]]
    assert max(fs) - min(fs) <= 0.05 and max(ss) - min(ss) <= 0.05, "readers should agree within ~5 points"
