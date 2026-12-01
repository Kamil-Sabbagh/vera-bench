"""Pipeline config: taxonomy ratios, model assignments, paths, retries."""
from __future__ import annotations
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO / "data" / "benchmark_synth"
CHANGE_SPECS_DIR = DATA_DIR / "change_specs"
SYNTHETIC_DOCS_DIR = DATA_DIR / "synthetic_docs"
BENCHMARK_ROWS_PATH = DATA_DIR / "benchmark_rows.jsonl"
REAL_ANCHOR_PATH = DATA_DIR / "real_anchor_rows.jsonl"
STATE_PATH = DATA_DIR / "state.json"
RESULTS_DIR = DATA_DIR / "results"

# How many synthetic changes to generate total. The taxonomy below sets the
# per-question-type breakdown of the resulting benchmark questions.
# 100 chosen so that round(ratio * 100) sums exactly to 100:
#   30 + 20 + 20 + 15 + 15 = 100
MIN_BENCHMARK_SIZE = 100

QUESTION_TYPE_TARGETS = {
    "temporal":         0.30,
    "cross_reference":  0.20,
    "topical_current":  0.20,
    "syntactical":      0.15,
    "refusal":          0.15,
}

CHANGE_TYPE_TARGETS = {
    "amend_replace":    0.30,
    "amend_add":        0.20,
    "amend_delete":     0.15,
    "reissue_split":    0.10,
    "reissue_merge":    0.10,
    "reissue_renumber": 0.15,
}

# model_key strings as used by src/llm_client.call_llm
AGENT_MODELS = {
    "editor":         "qwen_8b",
    "drafter":        "qwen_8b",
    "questioner":     "qwen_8b",
    "validator":      "qwen_8b",
    "annotator":      "qwen_8b",
    "sanity_checker": "qwen_8b",
    # Judge: ideally a different LLM family (GPT-4.1/Claude); both 235B
    # variants actually point to the same Thinking model and write answers
    # to `reasoning_content` (which our llm_client doesn't read), so they
    # return empty strings. qwen_8b puts answers in `content` and works.
    # Not family-independent, but functionally usable.
    "judge":          "qwen_8b",
}

MAX_AGENT_RETRIES = 3  # two re-prompts after first failure; keeps cost bounded


def target_count_for_type(qt: str, total: int) -> int:
    """Return round(ratio * total) for qt; 0 if qt is not in QUESTION_TYPE_TARGETS."""
    ratio = QUESTION_TYPE_TARGETS.get(qt, 0.0)
    return round(ratio * total)
