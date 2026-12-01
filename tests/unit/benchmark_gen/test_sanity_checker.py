from unittest.mock import patch, MagicMock
from src.benchmark_gen.agents.sanity_checker import SanityCheckerAgent

def test_sanity_checker_reports_reachable_when_gold_in_rows():
    a = SanityCheckerAgent()
    fake_rows = [
        {"norm": "sp_54_13330_2016", "local_id": "5.8", "preview": "..."},
        {"norm": "sp_55_13330_2017", "local_id": "1.1", "preview": "..."},
    ]
    with patch("src.benchmark_gen.agents.sanity_checker._retrieve",
               return_value=fake_rows):
        res = a.run(question="Q?", gold_clause_id="sp_54_13330_2016#5.8_v2",
                    corpus_scope=["sp_54_13330_2016", "sp_55_13330_2017"])
    assert res.ok is True
    assert res.payload["reachable"] is True
    assert res.payload["n_retrieved"] == 2

def test_sanity_checker_reports_unreachable():
    a = SanityCheckerAgent()
    with patch("src.benchmark_gen.agents.sanity_checker._retrieve",
               return_value=[]):
        res = a.run(question="Q?", gold_clause_id="sp_54_13330_2016#5.8_v2",
                    corpus_scope=["sp_54_13330_2016"])
    assert res.payload["reachable"] is False
