"""Smoke tests for the active Russian СП (construction) pipeline.

Two guarantees, both runnable with NO Neo4j and NO LLM:

1. **Importability** — every module the benchmark runner + app depend on imports
   cleanly. This is the regression the supervisor review flagged ("runner won't
   start: missing systems.py / baselines"); keep it green.
2. **Blind planning** — `SPQueryPlanner` classifies a question and extracts its
   structure from the TEXT ALONE (no task label injected). This is what makes the
   benchmark end-to-end rather than oracle-routed.
"""
import importlib

import pytest


# ── 1. Importability ─────────────────────────────────────────────────────────

# The active Russian СП pipeline. (Brazilian benchmark baselines live on the
# `brazilian-archive` branch and are not part of this branch.)
ACTIVE_MODULES = [
    "src.benchmark.sp_query_planner",
    "src.benchmark.sp_retriever",
    "src.benchmark.sp_hierarchical_system",
    "src.benchmark_gen.judge",
    "src.benchmark_gen.schemas",
    "src.ingestion.sp_graph_loader",
    "src.parser.sp_parser",
]


@pytest.mark.parametrize("mod", ACTIVE_MODULES)
def test_active_module_imports(mod):
    assert importlib.import_module(mod) is not None


# ── 2. Blind planning (no oracle task, no Neo4j, no LLM) ─────────────────────

@pytest.fixture(scope="module")
def planner():
    from src.benchmark.sp_query_planner import SPQueryPlanner
    return SPQueryPlanner()


def test_point_in_time_extracts_norm_and_clause(planner):
    from src.benchmark.sp_query_planner import QueryType
    plan = planner.plan("Какое требование пункта 7.6.1 СП 545.1325800.2025?")
    assert plan.query_type == QueryType.POINT_IN_TIME
    assert plan.target_norm == "sp_545_1325800_2025"
    assert plan.target_local_id == "7.6.1"


def test_topical_routes_to_semantic(planner):
    from src.benchmark.sp_query_planner import QueryType
    plan = planner.plan("Какие требования к звукоизоляции в жилых зданиях?")
    assert plan.query_type == QueryType.SEMANTIC
    assert plan.target_norm is None and plan.target_local_id is None


def test_diff_intent_detected(planner):
    plan = planner.plan(
        "Как изменились допустимые уровни шума по сравнению с предыдущей редакцией?")
    assert plan.wants_diff is True


def test_amendment_routes_to_provenance(planner):
    from src.benchmark.sp_query_planner import QueryType
    plan = planner.plan("Какое Изменение № 2 затронуло пункт 5.8?")
    assert plan.query_type == QueryType.PROVENANCE
    assert plan.amendment_number == 2


# ── 3. Parser: definition entries in "Термины и определения" (no corpus needed) ─

# Both OCR formats the parser must recognise as their own clauses. These were
# previously swallowed into clause 3.1 (lowercase term / bare-id-on-its-line),
# making "what is X?" questions unanswerable across most norms.
_TERMS_BLOCK = [
    "3 Термины, определения и сокращения",
    "",
    "3.1 Термины и определения",
    "",
    "В настоящем своде правил применены следующие термины:",
    "",
    "3.1.1 горячая зона: Функциональное выделенное пространство.",   # format A
    "",
    "3.1.12",                                                          # format B
    "",
    "электрогенераторная установка: Электроустановка, состоящая из генератора.",
    "",
    "4 Общие положения",
    "",
    "4.1 Требования к зданиям и помещениям применяются согласно проекту.",
]


def test_collect_headings_parses_both_definition_formats():
    from src.parser.sp_parser import _collect_headings
    recs = _collect_headings(_TERMS_BLOCK)
    by_id = {cid: title for (_i, cid, title, _lvl, _ap, _pg) in recs}
    # both definition entries became their own clauses
    assert "3.1.1" in by_id and "3.1.12" in by_id
    # format A keeps the full definition in the title (body is empty → title-fallback)
    assert "горячая зона" in by_id["3.1.1"]
    # format B uses the term (up to the colon) as a clean title
    assert by_id["3.1.12"] == "электрогенераторная установка"


def test_collect_headings_does_not_treat_normal_clauses_as_definitions():
    """Outside the terms section, a deep-numbered line must NOT be mis-read as a
    definition entry (the relaxed rule is scoped to 'Термины и определения')."""
    from src.parser.sp_parser import _collect_headings
    recs = _collect_headings(_TERMS_BLOCK)
    ids = {cid for (_i, cid, *_rest) in recs}
    # 4.1 is a normal heading (uppercase title, same line) — present and correct
    assert "4.1" in ids
    # the section number 3.1 itself is a heading, not a swallowed definition
    assert "3.1" in ids
