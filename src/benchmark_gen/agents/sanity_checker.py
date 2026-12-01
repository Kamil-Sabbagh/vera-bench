"""A5 — SanityChecker.

Run the question through TAPIR's retrieval and confirm that the
gold_clause_id appears in the top-N retrieved rows.

This is NOT an LLM agent — it's a Python wrapper around the existing
app_construction._retrieve_for_free_form. We use the Agent class only
to get uniform AgentResult plumbing.
"""
from __future__ import annotations
from src.benchmark_gen.agents.base import Agent
from src.benchmark_gen.schemas import AgentResult


def _retrieve(question: str, scope: list[str]) -> list[dict]:
    """Indirection point so tests can mock retrieval."""
    import sys
    import types
    # Streamlit stub so we can import app_construction without runtime
    if "streamlit" not in sys.modules:
        _fake = types.ModuleType("streamlit")

        def _pt(*a, **kw):
            if a and callable(a[0]):
                return a[0]
            return lambda f: f
        _fake.cache_data = _fake.cache_resource = _pt
        _fake.set_page_config = lambda *a, **kw: None
        sys.modules["streamlit"] = _fake
    import app_construction
    return app_construction._retrieve_for_free_form(question, scope)


def _row_matches_clause(row: dict, gold_clause_id: str) -> bool:
    """Heuristic: gold_clause_id is '<norm>#<local_id>[_vN]' — check both."""
    norm_part, _, rest = gold_clause_id.partition("#")
    local = rest.split("_v")[0]
    return (row.get("norm") == norm_part and row.get("local_id") == local)


class SanityCheckerAgent(Agent):
    name = "sanity_checker"
    model_key = "n/a"

    def build_user_prompt(self, **kw) -> str:
        return ""  # not used — overrides abstract method

    def run(self, *, question: str, gold_clause_id: str,
            corpus_scope: list[str], max_retries: int = 1) -> AgentResult:
        try:
            rows = _retrieve(question, corpus_scope)
        except Exception as e:
            return AgentResult(ok=False, payload={}, error=f"retrieve failed: {e}")
        reachable = any(_row_matches_clause(r, gold_clause_id) for r in rows)
        return AgentResult(ok=True, payload={
            "reachable": reachable,
            "n_retrieved": len(rows),
            "rank_of_gold": next(
                (i for i, r in enumerate(rows)
                 if _row_matches_clause(r, gold_clause_id)),
                None,
            ),
        }, attempts=1)
