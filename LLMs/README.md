# LLM Access Guide

This project's pipelines and benchmarks call LLMs through a small adapter
(`src/llm_client.py`) that reads endpoint configuration from a local secrets
file (`LLMs/secrets.yaml`) which is **never** committed.

## Quick start

1. Copy the template:
   ```bash
   cp LLMs/secrets.yaml.template LLMs/secrets.yaml
   ```
2. Edit `LLMs/secrets.yaml` with your endpoint(s) — see the template for the
   schema. The adapter expects an OpenAI-compatible chat-completions API.
3. Confirm it works:
   ```python
   from src.llm_client import call_llm
   print(call_llm("Hello", max_tokens=8, model_key="qwen_8b"))
   ```

## Supported models (out of the box)

| Model key | Suggested model | Notes |
|---|---|---|
| `qwen_8b` | `Qwen/Qwen3-8B` | Fast articulator + ingestion extraction |
| `qwen_thinking` | `Qwen3-235B-A22B-Thinking-2507` | Strong cross-judge for evaluation |
| `qwen_instruct` | Any large Qwen Instruct variant | General-purpose reasoning |

You can add new model keys by extending `LLMs/secrets.yaml` and consuming the
adapter's `model_key=` parameter. The adapter is a thin wrapper over the
OpenAI Python SDK with one extra: it passes `chat_template_kwargs.enable_thinking`
when calling Qwen3 *Thinking* variants.

## What's needed

- An OpenAI-compatible chat-completions endpoint (vLLM, llama.cpp's
  `openai_api_server`, OpenRouter, Anthropic's compatibility shim, etc.)
- An API key (use a dummy string if your endpoint is unauthenticated)
- The `openai` Python SDK (already in `requirements.txt`)

## Why this layer exists

The benchmarks need to evaluate behaviour under *specific* LLMs (an 8 B
"articulator" vs. a 235 B "cross-judge", for example) and to reproduce
results across runs. The adapter centralises that contract: every call
site declares `model_key=`, the secrets file binds keys to endpoints, and
nothing in the benchmark code knows or cares which physical machine is
serving the model.

## Files in this directory

| File | Purpose |
|---|---|
| `secrets.yaml.template` | The schema you fill in to configure endpoints |
| `secrets.yaml` | **(gitignored)** Your actual config |
| `adapter.py` | OpenAI-SDK wrapper (used by `src/llm_client.py`) |
| `QUICK_START.md` | Five-minute setup walkthrough |
| `__init__.py` | Package marker |

The full integration guide and a detailed alternative-LLMs walkthrough were
removed prior to public release because they contained organisation-specific
infrastructure (private SSH tunnels, internal IP addresses). The adapter
itself remains generic and works against any OpenAI-compatible endpoint.
