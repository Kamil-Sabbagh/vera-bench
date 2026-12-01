from src.benchmark_gen.config import (
    QUESTION_TYPE_TARGETS, CHANGE_TYPE_TARGETS, AGENT_MODELS,
    DATA_DIR, BENCHMARK_ROWS_PATH,
    target_count_for_type, MIN_BENCHMARK_SIZE,
)

def test_taxonomy_ratios_sum_to_one():
    assert abs(sum(QUESTION_TYPE_TARGETS.values()) - 1.0) < 1e-6

def test_change_type_targets_sum_to_one():
    assert abs(sum(CHANGE_TYPE_TARGETS.values()) - 1.0) < 1e-6

def test_all_agents_assigned_a_model():
    for agent in ("editor", "drafter", "questioner", "validator", "annotator", "sanity_checker"):
        assert agent in AGENT_MODELS
        assert AGENT_MODELS[agent] in ("qwen_8b", "claude_haiku", "gpt_4_1")

def test_target_count_for_type_sums_to_total():
    total = sum(target_count_for_type(qt, MIN_BENCHMARK_SIZE)
                for qt in QUESTION_TYPE_TARGETS)
    assert total == MIN_BENCHMARK_SIZE

def test_data_dir_paths_under_data_benchmark_synth():
    assert "benchmark_synth" in str(DATA_DIR)
    assert str(BENCHMARK_ROWS_PATH).endswith("benchmark_rows.jsonl")
