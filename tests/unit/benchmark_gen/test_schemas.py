import pytest
from pydantic import ValidationError
from src.benchmark_gen.schemas import (
    ChangeSpec, BenchmarkRow, WrongAnswer, AgentResult, PipelineState,
)

def test_change_spec_amendment_valid():
    spec = ChangeSpec(
        change_id="chg_001",
        change_type="amend_replace",
        target_norm="sp_54_13330_2016",
        target_clause="5.8",
        old_text_snippet="высота потолков не менее 2.7 м",
        new_text_snippet="высота потолков не менее 2.5 м",
        rationale="lowered ceiling height requirement",
        question_type="temporal",
    )
    assert spec.change_type == "amend_replace"

def test_change_spec_rejects_unknown_type():
    with pytest.raises(ValidationError):
        ChangeSpec(
            change_id="chg_002", change_type="bogus",
            target_norm="x", target_clause="1.1",
            old_text_snippet="a", new_text_snippet="b",
            rationale="r", question_type="temporal",
        )

def test_benchmark_row_full():
    row = BenchmarkRow(
        row_id="row_001",
        change_id="chg_001",
        question="Какова требуемая высота потолков в СП 54?",
        question_type="temporal",
        gold_clause_id="sp_54_2016#5.8_v2",
        gold_answer="2.5 м (после Изм. № 1)",
        wrong_answers=[WrongAnswer(text="2.7 м", reason="outdated", label="wrong:outdated")],
        source_norm="sp_54_13330_2016",
        generator_chain_version="v1",
    )
    assert row.wrong_answers[0].label == "wrong:outdated"

def test_pipeline_state_roundtrip(tmp_path):
    state = PipelineState(completed_change_ids=["chg_001"], next_change_index=2)
    p = tmp_path / "s.json"
    p.write_text(state.model_dump_json())
    loaded = PipelineState.model_validate_json(p.read_text())
    assert loaded.next_change_index == 2
    assert loaded.completed_change_ids == ["chg_001"]
    assert loaded.failed_change_ids == []
    assert loaded.taxonomy_counts == {}


def test_agent_result_defaults():
    r = AgentResult(ok=True, payload={"x": 1})
    assert r.ok is True
    assert r.payload == {"x": 1}
    assert r.error is None
    assert r.attempts == 1
    assert r.raw_text == ""


def test_agent_result_failure_with_error():
    r = AgentResult(ok=False, error="parse failed", attempts=3)
    assert r.ok is False
    assert r.payload == {}
    assert r.error == "parse failed"
    assert r.attempts == 3
