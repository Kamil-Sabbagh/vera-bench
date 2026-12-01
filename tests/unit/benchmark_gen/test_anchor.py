from unittest.mock import patch
from src.benchmark_gen.anchor import build_anchor_rows


def test_build_anchor_rows_yields_real_amendment_pairs():
    fake_pairs = [{
        "norm_id": "sp_54_13330_2016",
        "izm_norm_id": "izm1_k_sp_54_13330_2016",
        "clause": "4.6",
        "v1_text": "Старая редакция пункта 4.6.",
        "v2_text": "Новая редакция пункта 4.6.",
        "verb": "replace",
    }]
    with patch("src.benchmark_gen.anchor._query_real_amendments",
               return_value=fake_pairs):
        rows = build_anchor_rows()
    assert len(rows) == 1
    r = rows[0]
    assert r.question_type == "temporal"
    assert "4.6" in r.gold_clause_id
    labels = [w.label for w in r.wrong_answers]
    assert "wrong:outdated" in labels
