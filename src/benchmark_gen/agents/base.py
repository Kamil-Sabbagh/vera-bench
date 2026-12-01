"""Abstract base for the six pipeline agents.

Each subclass declares:
  - name, model_key, system_prompt (class attrs)
  - build_user_prompt(**kw) -> str
  - parse_response(raw_text) -> dict (raises ValueError if invalid)

The base provides .run(**kw) which calls the LLM with retry-on-parse-failure.
"""
from __future__ import annotations
import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Optional

from src.llm_client import call_llm
from src.benchmark_gen.schemas import AgentResult

logger = logging.getLogger(__name__)


def _extract_json(raw: str) -> Optional[dict]:
    """Best-effort JSON extraction from an LLM response.

    Tries (a) the whole stripped string, then (b) the first greedy {...} span
    found via regex (DOTALL). Returns None if neither parses as JSON.
    Greedy means: on input with two separate blobs, the span includes the
    text between them and json.loads fails — that's intentional, since
    well-behaved LLM responses contain at most one JSON object.
    """
    s = raw.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


class Agent(ABC):
    name: str = "base"
    model_key: str = "qwen_8b"
    system_prompt: str = ""
    max_tokens: int = 1000
    temperature: float = 0.2

    @abstractmethod
    def build_user_prompt(self, **kw) -> str:
        ...

    def parse_response(self, raw: str) -> dict:
        """Default: extract the first JSON block. Subclasses can override."""
        obj = _extract_json(raw)
        if obj is None:
            raise ValueError("no JSON object found in response")
        return obj

    def run(self, *, max_retries: int = 3, **kw) -> AgentResult:
        prompt = self.build_user_prompt(**kw)
        last_err: Optional[str] = None
        last_raw: str = ""
        for attempt in range(1, max_retries + 1):
            try:
                raw = call_llm(
                    prompt,
                    system_prompt=self.system_prompt,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    model_key=self.model_key,
                )
            except Exception as e:
                last_err = f"llm call failed: {e}"
                last_raw = ""
                continue
            last_raw = raw
            try:
                payload = self.parse_response(raw)
                return AgentResult(ok=True, payload=payload, raw_text=raw,
                                   attempts=attempt)
            except Exception as e:
                last_err = f"parse failed: {e}"
                logger.info("agent=%s attempt=%d parse failed: %s",
                            self.name, attempt, e)
        return AgentResult(ok=False, payload={}, raw_text=last_raw,
                           error=last_err, attempts=max_retries)
