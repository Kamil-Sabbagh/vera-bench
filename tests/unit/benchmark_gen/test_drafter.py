from unittest.mock import patch
import json
from src.benchmark_gen.agents.drafter import DrafterAgent
from src.benchmark_gen.schemas import ChangeSpec

_SPEC_AMEND = ChangeSpec(
    change_id="chg_001", change_type="amend_replace",
    target_norm="sp_54_13330_2016", target_clause="5.8",
    old_text_snippet="не менее 2.7 м", new_text_snippet="не менее 2.5 м",
    rationale="lower ceiling", question_type="temporal",
)

_VALID_DRAFT = json.dumps({
    "title": "Изменение № 5 к СП 54.13330.2016",
    "preamble": "Утверждено приказом Минстроя России от 01.01.2025 № 999/пр",
    "body": "Пункт 5.8 изложить в следующей редакции: «Высота помещений жилых зданий должна быть не менее 2.5 м.»",
    "doc_type": "amendment",
})

def test_drafter_produces_amendment_text():
    a = DrafterAgent()
    with patch("src.benchmark_gen.agents.base.call_llm", return_value=_VALID_DRAFT):
        res = a.run(spec=_SPEC_AMEND)
    assert res.ok is True
    assert res.payload["doc_type"] == "amendment"
    assert "5.8" in res.payload["body"]
    assert "2.5" in res.payload["body"]

def test_drafter_prompt_includes_register_few_shot():
    a = DrafterAgent()
    p = a.build_user_prompt(spec=_SPEC_AMEND)
    # The prompt should give the LLM Russian register cues — at minimum
    # the word "Изменение" or "приказ".
    assert "Изменение" in p or "приказ" in p.lower()
    assert "5.8" in p
