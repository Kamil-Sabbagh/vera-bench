from unittest.mock import patch
from src.benchmark_gen.judge import SyntheticBenchJudge
from src.benchmark_gen.schemas import BenchmarkRow, WrongAnswer

ROW = BenchmarkRow(
    row_id="row_001", change_id="chg_001",
    question="Какова минимальная высота помещений в СП 54?",
    question_type="temporal",
    gold_clause_id="sp_54_13330_2016#5.8_v2",
    gold_answer="2.5 м",
    wrong_answers=[WrongAnswer(text="2.7 м", reason="old",
                                label="wrong:outdated")],
    source_norm="sp_54_13330_2016",
)


def test_judge_returns_score_zero_to_one():
    j = SyntheticBenchJudge()
    with patch("src.benchmark_gen.judge.call_llm", return_value='{"score":3,"reason":"ok"}'):
        result = j.score(row=ROW, system_answer="Минимальная высота — 2.5 м.")
    assert 0.0 <= result["score"] <= 1.0
    assert result["raw_score"] == 3


def test_judge_penalizes_outdated_answer():
    """When system gives the wrong:outdated answer, score should be very low."""
    j = SyntheticBenchJudge()
    with patch("src.benchmark_gen.judge.call_llm", return_value='{"score":0,"reason":"outdated"}'):
        result = j.score(row=ROW, system_answer="2.7 м")
    assert result["score"] == 0.0
