"""Release-integrity regression checks (round-6 reviewer findings):
1. no released artifact row may contain an API-error sentinel;
2. doc tables must match the artifacts they cite (spot-check: famB multi-hop)."""
import json, glob
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"

def test_no_error_rows_in_released_artifacts():
    # Policy (supervisor review minor #3): API-error calls must be AUDITABLE, not silently
    # dropped. The multi-reader artifact therefore stores error rows explicitly, flagged with
    # hit=None so every aggregation excludes them; any OTHER artifact containing an error
    # sentinel is a release defect.
    bad = []
    for p in glob.glob(str(DATA / "*.json*")):
        if "cache" in p:
            continue
        name = Path(p).name
        txt = Path(p).read_text(errors="ignore")
        if '"(err' not in txt:
            continue
        if name == "sat_multireader_l2.json":
            rows = json.loads(txt)["rows"]
            unflagged = [r for r in rows if "(err" in str(r[6]) and r[4] is not None]
            assert not unflagged, f"error rows not flagged hit=None in {name}: {unflagged[:2]}"
            continue
        bad.append(name)
    assert not bad, f"error-sentinel rows in released artifacts: {bad}"

def test_doc_tables_match_artifact_spotcheck():
    d = json.loads((DATA / "v4h_eval.json").read_text())
    enc = d.get("provenance", {}).get("encoder")
    assert enc, "v4h_eval.json must record its encoder in provenance"
    # REAL doc-vs-artifact assertions (round-7 fix: the spot-check was a stub)
    doc = (DATA.parent.parent / "docs" / "V4_BENCHMARK_RESULTS.md").read_text()
    fb_mh = d["family_b"]["cat_acc"]["fair"]["temporal_multi_hop"]
    assert f"| temporal_multi_hop | 12 | 12 | 12 | 12 | **{fb_mh[1]}** | " in doc, \
        f"famB FAIR+ multi-hop doc cell != artifact ({fb_mh})"
    e2i = d["paraphrase"]["e2e_induced"]
    assert f"{e2i[1]}/{e2i[0]}" in doc, "paraphrase e2e_induced number not in doc"
    se = d["cat_acc"]["oracle"]["stop_early"]
    assert se[0] == 24 and se[1] == 0, "stop_early oracle cell changed; update docs"
    anchor = json.loads((DATA / "v4_anchor_eval.json").read_text())
    lv = anchor["total"]["located_version"]
    assert f"located + version-resolved (headered chunks) | {lv[1]}/23" in doc, \
        "anchor located row doc != artifact"


def test_validity_dossier_prose_matches_artifact():
    d = json.loads((DATA / "v4h_eval.json").read_text())
    val = (DATA.parent.parent / "docs" / "V4_VALIDITY.md").read_text()
    res = (DATA.parent.parent / "docs" / "V4_BENCHMARK_RESULTS.md").read_text()
    ho = d["heldout_cue_recall"]["held_out_4seeds"]
    assert f"{ho[0]}/{ho[1]}" in val and f"{ho[0]}/{ho[1]}" in res, "held-out recall prose stale"
    assert "0/8" not in val and "0/8" not in res, "stale 0/8 residual"
    e2i = d["paraphrase"]["e2e_induced"]
    assert f"{e2i[1]}/{e2i[0]}" in val, "validity paraphrase e2e stale"
    gd = d["gap_decomposition"]["cross_ref_implicit"]
    assert f"{gd[1]}/{gd[0]} vs {gd[2]}/{gd[0]}" in res, "gap decomposition prose stale"
