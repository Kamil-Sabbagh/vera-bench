# tests/unit/benchmark_gen/test_editor.py
from unittest.mock import patch
import json
from src.benchmark_gen.agents.editor import EditorAgent
from src.benchmark_gen.schemas import ChangeSpec

_SAMPLE_CLAUSES = [
    {"norm_id": "sp_54_13330_2016", "local_id": "5.8",
     "text": "Высота помещений жилых зданий должна быть не менее 2.7 м."},
    {"norm_id": "sp_54_13330_2016", "local_id": "9.12",
     "text": "Двери на путях эвакуации должны открываться по направлению выхода."},
]

_VALID_LLM_OUTPUT = json.dumps({
    "change_id": "chg_001",
    "change_type": "amend_replace",
    "target_norm": "sp_54_13330_2016",
    "target_clause": "5.8",
    "old_text_snippet": "не менее 2.7 м",
    "new_text_snippet": "не менее 2.5 м",
    "rationale": "Synthetic amendment lowering ceiling height for testing.",
    "question_type": "temporal",
})

def test_editor_returns_valid_change_spec():
    a = EditorAgent()
    with patch("src.benchmark_gen.agents.base.call_llm", return_value=_VALID_LLM_OUTPUT):
        res = a.run(real_clauses=_SAMPLE_CLAUSES, target_question_type="temporal",
                    target_change_type="amend_replace")
    assert res.ok is True
    spec = ChangeSpec.model_validate(res.payload)
    assert spec.change_type == "amend_replace"
    assert spec.target_clause == "5.8"

def test_editor_user_prompt_includes_clauses():
    a = EditorAgent()
    prompt = a.build_user_prompt(real_clauses=_SAMPLE_CLAUSES,
                                  target_question_type="temporal",
                                  target_change_type="amend_replace")
    assert "5.8" in prompt
    assert "amend_replace" in prompt
    assert "temporal" in prompt
