# Quick Start: Alternative LLMs

**Choose your LLM provider and copy the code snippet below:**

---

## Mock LLM (Testing - No API Key Required) ⚡

```python
from LLMs.adapter import configure_llm_provider
configure_llm_provider("mock")

# Now use SAT-Graph-RAG normally
from src.rag.llm_pipeline import LLMRetrievalPipeline
pipeline = LLMRetrievalPipeline()
result = pipeline.process_query("What did Article 214 say in 2005?")
print(result.answer)
```

**When to use**: Development, testing, CI/CD

---

## OpenAI GPT-4 (Production) 🚀

```python
import os
from LLMs.adapter import configure_llm_provider

os.environ["OPENAI_API_KEY"] = "sk-..."  # Your API key
configure_llm_provider("openai", model="gpt-4")

from src.rag.llm_pipeline import LLMRetrievalPipeline
pipeline = LLMRetrievalPipeline()
result = pipeline.process_query("What did Article 214 say in 2005?")
print(result.answer)
```

**When to use**: Production, high accuracy required
**Cost**: ~$0.03 per 1K tokens

---

## Anthropic Claude (Production) 🎯

```python
import os
from LLMs.adapter import configure_llm_provider

os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."  # Your API key
configure_llm_provider("anthropic", model="claude-3-5-sonnet-20241022")

from src.rag.llm_pipeline import LLMRetrievalPipeline
pipeline = LLMRetrievalPipeline()
result = pipeline.process_query("What did Article 214 say in 2005?")
print(result.answer)
```

**When to use**: Production, structured output needed
**Cost**: ~$0.015 per 1K tokens (cheaper than GPT-4)

---

## Ollama (Local/Privacy) 🔒

```bash
# Terminal 1: Start Ollama server
ollama serve

# Terminal 2: Pull model (first time only)
ollama pull llama3.1
```

```python
from LLMs.adapter import configure_llm_provider

configure_llm_provider("ollama", model="llama3.1")

from src.rag.llm_pipeline import LLMRetrievalPipeline
pipeline = LLMRetrievalPipeline()
result = pipeline.process_query("What did Article 214 say in 2005?")
print(result.answer)
```

**When to use**: Privacy-sensitive data, offline use
**Cost**: Free (runs locally)

---

## Test Everything Works

```bash
# Run comprehensive test suite
python scripts/test_pipeline_with_mock_llm.py
```

Expected output:
```
✅ Information extraction from queries
✅ Cypher query generation
✅ Answer generation from retrieved docs
✅ Component isolation and testing
⚠️  Full pipeline (needs Neo4j running)
```

---

## Important Notes

1. **Call `configure_llm_provider()` BEFORE importing components**
   ```python
   # ✅ Correct
   configure_llm_provider("openai")
   from src.rag.information_extractor import InformationExtractor

   # ❌ Wrong
   from src.rag.information_extractor import InformationExtractor
   configure_llm_provider("openai")  # Too late!
   ```

2. **Set API keys in environment** (for OpenAI/Anthropic)
   ```bash
   export OPENAI_API_KEY="sk-..."
   export ANTHROPIC_API_KEY="sk-ant-..."
   ```

3. **Start Ollama server first** (for Ollama)
   ```bash
   ollama serve  # Keep running in separate terminal
   ```

---

## Need Help?

- **Endpoint setup + supported providers**: See `LLMs/README.md`
- **Adapter source**: `LLMs/adapter.py`
- **Test script**: Run `python scripts/test_pipeline_with_mock_llm.py`
