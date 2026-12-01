from unittest.mock import patch
import json
from src.benchmark_gen.agents.annotator import AnnotatorAgent
from src.benchmark_gen.schemas import ChangeSpec

_SPEC = ChangeSpec(
    change_id="chg_001", change_type="amend_replace",
    target_norm="sp_54_13330_2016", target_clause="5.8",
    old_text_snippet="не менее 2.7 м", new_text_snippet="не менее 2.5 м",
    rationale="lower ceiling", question_type="temporal",
)

_VALID = json.dumps({
    "gold_clause_id": "sp_54_13330_2016#5.8_v2",
    "gold_answer": "2.5 м (после Изм. № 5)",
    "wrong_answers": [
        {"text": "2.7 м", "reason": "old value before amendment",
         "label": "wrong:outdated"},
        {"text": "3.0 м", "reason": "never appeared in the corpus",
         "label": "wrong:hallucinated"},
    ],
})

def test_annotator_extracts_gold_and_wrongs():
    a = AnnotatorAgent()
    with patch("src.benchmark_gen.agents.base.call_llm", return_value=_VALID):
        res = a.run(question="Какова минимальная высота помещений в СП 54?",
                    spec=_SPEC)
    assert res.payload["gold_answer"].startswith("2.5")
    labels = [w["label"] for w in res.payload["wrong_answers"]]
    assert "wrong:outdated" in labels
