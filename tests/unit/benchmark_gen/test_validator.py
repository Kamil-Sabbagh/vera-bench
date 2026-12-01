# tests/unit/benchmark_gen/test_validator.py
from unittest.mock import patch
import json
from src.benchmark_gen.agents.validator import ValidatorAgent
from src.benchmark_gen.schemas import ChangeSpec

_SPEC = ChangeSpec(
    change_id="chg_001", change_type="amend_replace",
    target_norm="sp_54_13330_2016", target_clause="5.8",
    old_text_snippet="не менее 2.7 м", new_text_snippet="не менее 2.5 м",
    rationale="lower ceiling", question_type="temporal",
)

def test_validator_accepts_good_question():
    a = ValidatorAgent()
    pass_json = json.dumps({"verdict": "PASS", "reason": "clear and answerable"})
    with patch("src.benchmark_gen.agents.base.call_llm", return_value=pass_json):
        res = a.run(question="Какова минимальная высота помещений в СП 54?",
                    spec=_SPEC)
    assert res.payload["verdict"] == "PASS"

def test_validator_rejects_ambiguous():
    a = ValidatorAgent()
    rej = json.dumps({"verdict": "REJECT", "reason": "too vague"})
    with patch("src.benchmark_gen.agents.base.call_llm", return_value=rej):
        res = a.run(question="что-то про здания?", spec=_SPEC)
    assert res.payload["verdict"] == "REJECT"
