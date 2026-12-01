from unittest.mock import MagicMock
import json
from pathlib import Path
from src.benchmark_gen.manager import Manager
from src.benchmark_gen.schemas import AgentResult


def _ok(payload):
    return AgentResult(ok=True, payload=payload, attempts=1)


def _stub_agents():
    """Return mocks for all 6 agents that produce one valid row."""
    editor = MagicMock()
    editor.run.return_value = _ok({
        "change_id": "chg_001",
        "change_type": "amend_replace",
        "target_norm": "sp_54_13330_2016",
        "target_clause": "5.8",
        "old_text_snippet": "2.7", "new_text_snippet": "2.5",
        "rationale": "lower", "question_type": "temporal",
    })
    drafter = MagicMock()
    drafter.run.return_value = _ok({
        "title": "Изм. № 99", "preamble": "", "body": "...",
        "doc_type": "amendment"})
    questioner = MagicMock()
    questioner.run.return_value = _ok({
        "question": "Какова минимальная высота?", "question_type": "temporal"})
    validator = MagicMock()
    validator.run.return_value = _ok({"verdict": "PASS", "reason": "ok"})
    annotator = MagicMock()
    annotator.run.return_value = _ok({
        "gold_clause_id": "sp_54_13330_2016#5.8_v2",
        "gold_answer": "2.5 м",
        "wrong_answers": [{"text": "2.7 м", "reason": "old",
                           "label": "wrong:outdated"}],
    })
    sanity = MagicMock()
    sanity.run.return_value = _ok({"reachable": True, "n_retrieved": 3,
                                    "rank_of_gold": 0})
    return editor, drafter, questioner, validator, annotator, sanity


def test_manager_runs_one_change_end_to_end(tmp_path):
    agents = _stub_agents()
    mgr = Manager(
        editor=agents[0], drafter=agents[1], questioner=agents[2],
        validator=agents[3], annotator=agents[4], sanity_checker=agents[5],
        output_dir=tmp_path,
    )
    sample_clauses = [{"norm_id": "sp_54_13330_2016", "local_id": "5.8",
                       "text": "2.7 м"}]
    row = mgr.process_one(real_clauses=sample_clauses,
                           target_question_type="temporal",
                           target_change_type="amend_replace",
                           change_id="chg_001",
                           corpus_scope=["sp_54_13330_2016"])
    assert row is not None
    assert row.change_id == "chg_001"
    assert row.gold_answer == "2.5 м"


def test_manager_persists_row_jsonl(tmp_path):
    agents = _stub_agents()
    mgr = Manager(
        editor=agents[0], drafter=agents[1], questioner=agents[2],
        validator=agents[3], annotator=agents[4], sanity_checker=agents[5],
        output_dir=tmp_path,
    )
    sample = [{"norm_id": "sp_54_13330_2016", "local_id": "5.8", "text": "t"}]
    mgr.process_one(real_clauses=sample, target_question_type="temporal",
                     target_change_type="amend_replace", change_id="chg_001",
                     corpus_scope=["sp_54_13330_2016"])
    rows_file = tmp_path / "benchmark_rows.jsonl"
    assert rows_file.exists()
    lines = rows_file.read_text().strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["change_id"] == "chg_001"


def test_manager_skips_when_validator_rejects(tmp_path):
    agents = list(_stub_agents())
    agents[3].run.return_value = _ok({"verdict": "REJECT", "reason": "vague"})
    mgr = Manager(
        editor=agents[0], drafter=agents[1], questioner=agents[2],
        validator=agents[3], annotator=agents[4], sanity_checker=agents[5],
        output_dir=tmp_path,
    )
    sample = [{"norm_id": "sp_54_13330_2016", "local_id": "5.8", "text": "t"}]
    row = mgr.process_one(real_clauses=sample, target_question_type="temporal",
                           target_change_type="amend_replace", change_id="chg_001",
                           corpus_scope=["sp_54_13330_2016"])
    assert row is None
    # annotator + sanity should NOT have been called
    agents[4].run.assert_not_called()
    agents[5].run.assert_not_called()


def test_manager_run_until_targets_met_stops_at_target(tmp_path):
    agents = _stub_agents()

    # Editor cycles through question types based on requested target
    def editor_side_effect(**kw):
        qt = kw["target_question_type"]
        ct = kw["target_change_type"]
        cid = kw["change_id"]
        return _ok({
            "change_id": cid, "change_type": ct,
            "target_norm": "sp_54_13330_2016", "target_clause": "5.8",
            "old_text_snippet": "a", "new_text_snippet": "b",
            "rationale": "r", "question_type": qt,
        })
    agents[0].run.side_effect = editor_side_effect

    mgr = Manager(
        editor=agents[0], drafter=agents[1], questioner=agents[2],
        validator=agents[3], annotator=agents[4], sanity_checker=agents[5],
        output_dir=tmp_path,
    )
    sample = [{"norm_id": "sp_54_13330_2016", "local_id": "5.8", "text": "t"}]
    targets = {"temporal": 2, "topical_current": 1}
    n = mgr.run_until_targets_met(
        real_clauses_fn=lambda: sample,
        corpus_scope=["sp_54_13330_2016"],
        per_type_targets=targets,
        change_type_pool=["amend_replace"],
    )
    assert n == 3  # 2 + 1
    assert mgr.state.taxonomy_counts["temporal"] == 2
    assert mgr.state.taxonomy_counts["topical_current"] == 1
