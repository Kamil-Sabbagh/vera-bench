# tests/unit/benchmark_gen/test_questioner.py
from unittest.mock import patch
import json
import inspect
from src.benchmark_gen.agents.questioner import QuestionerAgent
from src.benchmark_gen.schemas import ChangeSpec

_SPEC = ChangeSpec(
    change_id="chg_001", change_type="amend_replace",
    target_norm="sp_54_13330_2016", target_clause="5.8",
    old_text_snippet="не менее 2.7 м", new_text_snippet="не менее 2.5 м",
    rationale="lower ceiling", question_type="temporal",
)

_VALID_Q = json.dumps({
    "question": "Какова минимальная высота помещений в жилых зданиях согласно СП 54?",
    "question_type": "temporal",
})

def test_questioner_returns_question():
    a = QuestionerAgent()
    with patch("src.benchmark_gen.agents.base.call_llm", return_value=_VALID_Q):
        res = a.run(spec=_SPEC)
    assert res.ok is True
    assert "СП 54" in res.payload["question"]

def test_questioner_build_user_prompt_signature_excludes_drafter_text():
    """Leakage guard: build_user_prompt must NOT accept a drafter_text kwarg.

    This is enforced by signature so a future maintainer can't accidentally
    pass the drafter output and let the questioner mirror its vocabulary.
    """
    sig = inspect.signature(QuestionerAgent.build_user_prompt)
    assert "drafter_text" not in sig.parameters
    assert "synthetic_doc" not in sig.parameters
