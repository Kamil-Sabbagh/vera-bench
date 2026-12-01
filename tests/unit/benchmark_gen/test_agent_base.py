import pytest
from unittest.mock import patch
from src.benchmark_gen.agents.base import Agent, _extract_json
from src.benchmark_gen.schemas import AgentResult

def test_extract_json_clean():
    assert _extract_json('{"a": 1}') == {"a": 1}

def test_extract_json_with_prose():
    raw = "Here is your JSON:\n{\"a\": 1, \"b\": \"x\"}\nThat's it."
    assert _extract_json(raw) == {"a": 1, "b": "x"}

def test_extract_json_returns_none_on_garbage():
    assert _extract_json("no json here") is None

class _StubAgent(Agent):
    name = "stub"
    model_key = "qwen_8b"
    system_prompt = "be helpful"
    def build_user_prompt(self, **kw): return "hello"
    # No override — uses base class's default JSON-extraction parse_response.

def test_agent_retries_on_invalid_json():
    a = _StubAgent()
    with patch("src.benchmark_gen.agents.base.call_llm") as m:
        m.side_effect = ["garbage", '{"x":1}']
        res = a.run()
    assert res.ok is True
    assert res.attempts == 2

def test_agent_gives_up_after_max_retries():
    a = _StubAgent()
    with patch("src.benchmark_gen.agents.base.call_llm") as m:
        m.return_value = "garbage every time"
        res = a.run(max_retries=2)
    assert res.ok is False
    assert res.attempts == 2
