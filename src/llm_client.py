"""Shared LLM client for pipeline calls (extraction, question generation).

Calls an OpenAI-compatible chat-completions endpoint configured in
`LLMs/secrets.yaml`. Works with any compatible backend (vLLM, llama.cpp's
openai_api_server, OpenRouter, etc.). See `LLMs/README.md` for setup.

Usage:
    from src.llm_client import call_llm

    response_text = call_llm(user_prompt, system_prompt=...)
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_SECRETS_PATH = Path(__file__).parent.parent / "LLMs" / "secrets.yaml"


def _load_qwen_config(model_key: str = "qwen_thinking") -> dict:
    """Load a model config from secrets.yaml. Raises if not found."""
    try:
        import yaml
        with open(_SECRETS_PATH) as f:
            cfg = yaml.safe_load(f)
        qwen = cfg.get(model_key)
        if not qwen:
            raise KeyError(f"{model_key} key missing from secrets.yaml")
        return qwen
    except FileNotFoundError:
        raise RuntimeError(
            f"LLM secrets not found at {_SECRETS_PATH}. "
            "Copy LLMs/secrets.yaml.template to LLMs/secrets.yaml and fill in "
            "your OpenAI-compatible endpoint URL + API key. "
            "See LLMs/README.md for setup details."
        )


def call_llm(
    user_prompt: str,
    system_prompt: str = "",
    max_tokens: int = 4096,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    model_key: str = "qwen_thinking",
) -> str:
    """Call a Qwen3 model via the configured OpenAI-compatible endpoint.

    Args:
        user_prompt: The user message content.
        system_prompt: Optional system message.
        max_tokens: Maximum output tokens.
        temperature: Sampling temperature (0 = deterministic).
        model_key: Key in secrets.yaml — "qwen_thinking" (235B) or "qwen_8b".

    Returns:
        Response text string.

    Raises:
        RuntimeError: If the endpoint is unreachable or secrets.yaml is missing.
    """
    cfg = _load_qwen_config(model_key)

    try:
        return _call_qwen(user_prompt, system_prompt, max_tokens, temperature, cfg, enable_thinking)
    except Exception as e:
        raise RuntimeError(
            f"Qwen3 call failed: {e}\n"
            f"Check your LLMs/secrets.yaml — make sure the endpoint at "
            f"'{cfg.get('model_url')}' is reachable and the API key is valid.\n"
            f"See LLMs/README.md for setup instructions."
        ) from e


def _call_qwen(
    user_prompt: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
    cfg: dict,
    enable_thinking: bool = False,
) -> str:
    from openai import OpenAI

    client = OpenAI(
        base_url=cfg["model_url"],
        api_key=cfg["api_key"],
        # bounded: a dead tunnel connection otherwise blocks ~600s x retries per call
        # (300s still accommodates 100K-token prefills on the 235B at the top scale tier)
        timeout=300.0,
        max_retries=1,
    )

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    # All Qwen3 models support enable_thinking via chat_template_kwargs.
    # Always pass it explicitly — 8B defaults to thinking mode if omitted.
    extra_body: dict = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}

    resp = client.chat.completions.create(
        model=cfg["model"],
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        extra_body=extra_body or None,
        timeout=300,
    )

    content = resp.choices[0].message.content or ""
    # Strip Qwen3 <think>...</think> reasoning block if present
    if "<think>" in content and "</think>" in content:
        content = content[content.rfind("</think>") + len("</think>"):].strip()

    return content
