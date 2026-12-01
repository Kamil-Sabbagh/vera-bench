"""
Alternative LLM Implementations for Testing SAT-Graph-RAG

Since Qwen servers are not accessible, this module provides alternative LLM options:
1. OpenAI API (GPT-4, GPT-3.5-turbo)
2. Anthropic Claude API
3. Local Ollama (free, no API key needed)
4. Mock responses (for testing architecture)

Usage:
    from LLMs.alternative_llms import get_llm_client

    llm = get_llm_client("openai")  # or "anthropic", "ollama", "mock"
    response = llm.complete("What is Article 5?", document_text="...")
"""

import os
from typing import Optional, Dict, Any, Literal
from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """Base class for LLM implementations."""

    @abstractmethod
    def complete(
        self,
        prompt: str,
        document_text: str = "",
        temperature: float = 0.7,
        system_prompt: str = "You are a helpful assistant specializing in legal document analysis."
    ) -> str:
        """Complete a prompt with optional document context."""
        pass


class OpenAILLM(BaseLLM):
    """OpenAI API implementation (GPT-4, GPT-3.5-turbo)."""

    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        """
        Initialize OpenAI client.

        Args:
            model: Model name (gpt-4, gpt-3.5-turbo, etc.)
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found. Set it in .env or pass as parameter")

        self.model = model
        self.client = OpenAI(api_key=self.api_key)
        print(f"✅ OpenAI LLM initialized with model: {model}")

    def complete(
        self,
        prompt: str,
        document_text: str = "",
        temperature: float = 0.7,
        system_prompt: str = "You are a helpful assistant specializing in legal document analysis."
    ) -> str:
        """Complete using OpenAI API."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        if document_text:
            messages.append({
                "role": "user",
                "content": f"Document text:\n{document_text}"
            })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature
        )

        return response.choices[0].message.content


class AnthropicLLM(BaseLLM):
    """Anthropic Claude API implementation."""

    def __init__(self, model: str = "claude-3-5-sonnet-20241022", api_key: Optional[str] = None):
        """
        Initialize Anthropic client.

        Args:
            model: Model name (claude-3-5-sonnet-20241022, claude-3-opus-20240229, etc.)
            api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var)
        """
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("anthropic package required. Install with: pip install anthropic")

        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY not found. Set it in .env or pass as parameter")

        self.model = model
        self.client = Anthropic(api_key=self.api_key)
        print(f"✅ Anthropic LLM initialized with model: {model}")

    def complete(
        self,
        prompt: str,
        document_text: str = "",
        temperature: float = 0.7,
        system_prompt: str = "You are a helpful assistant specializing in legal document analysis."
    ) -> str:
        """Complete using Anthropic API."""
        user_message = prompt
        if document_text:
            user_message = f"{prompt}\n\nDocument text:\n{document_text}"

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_message}
            ]
        )

        return response.content[0].text


class OllamaLLM(BaseLLM):
    """Local Ollama implementation (free, no API key needed)."""

    def __init__(self, model: str = "llama3.1", base_url: str = "http://localhost:11434"):
        """
        Initialize Ollama client.

        Args:
            model: Model name (llama3.1, mistral, etc.)
            base_url: Ollama server URL (default: http://localhost:11434)

        Note: Requires Ollama to be installed and running:
            brew install ollama  # or download from ollama.ai
            ollama serve
            ollama pull llama3.1
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

        self.model = model
        self.base_url = base_url
        self.client = OpenAI(
            base_url=f"{base_url}/v1",
            api_key="ollama"  # Ollama doesn't need real API key
        )
        print(f"✅ Ollama LLM initialized with model: {model}")
        print(f"   Server: {base_url}")
        print(f"   Note: Make sure Ollama is running (ollama serve)")

    def complete(
        self,
        prompt: str,
        document_text: str = "",
        temperature: float = 0.7,
        system_prompt: str = "You are a helpful assistant specializing in legal document analysis."
    ) -> str:
        """Complete using Ollama local LLM."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        if document_text:
            messages.append({
                "role": "user",
                "content": f"Document text:\n{document_text}"
            })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature
        )

        return response.choices[0].message.content


class MockLLM(BaseLLM):
    """Mock LLM for testing architecture without real LLM calls."""

    def __init__(self):
        """Initialize mock LLM."""
        import re
        self.re = re
        print("✅ Mock LLM initialized (returns predefined responses for testing)")

    def _extract_query_text(self, prompt: str) -> str:
        """Extract the actual query from the prompt (between 'Query:' and 'Return JSON')."""
        # Find text between "Query:" and "Return JSON format:" or end of text
        match = self.re.search(r'Query:\s*["\']?(.+?)["\']?\s*(?:Return JSON|$)', prompt, self.re.DOTALL | self.re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return prompt  # Fallback to full prompt

    def _extract_article_number(self, text: str) -> Optional[str]:
        """Extract article number from text."""
        # Extract only from the query part
        query_text = self._extract_query_text(text)

        # Match "Article 214" or "Art 214" or "Art. 214"
        match = self.re.search(r'(?:article|art\.?)\s+(\d+)', query_text, self.re.IGNORECASE)
        if match:
            return match.group(1)
        return None

    def _extract_date(self, text: str) -> Optional[str]:
        """Extract ISO date from text."""
        # Extract only from the query part
        query_text = self._extract_query_text(text)

        # Match YYYY-MM-DD format
        match = self.re.search(r'(\d{4})-(\d{2})-(\d{2})', query_text)
        if match:
            return match.group(0)
        return None

    def complete(
        self,
        prompt: str,
        document_text: str = "",
        temperature: float = 0.7,
        system_prompt: str = "You are a helpful assistant specializing in legal document analysis."
    ) -> str:
        """Return mock response based on prompt patterns."""
        prompt_lower = prompt.lower()

        # Query generation - CHECK THIS FIRST (before extraction)
        if "cypher" in prompt_lower or "neo4j" in prompt_lower:
            # Extract article and date from the **Extracted Information** section
            # Look for patterns like "Articles: ['229']" and "Dates: ['2025-08-01']"
            articles_match = self.re.search(r'Articles:\s*\[([^\]]+)\]', prompt)
            dates_match = self.re.search(r'Dates:\s*\[([^\]]+)\]', prompt)

            article = None
            date = None

            if articles_match:
                # Extract first article number from list like "['229']"
                articles_str = articles_match.group(1)
                article_num_match = self.re.search(r'["\']?(\d+)["\']?', articles_str)
                if article_num_match:
                    article = article_num_match.group(1)

            if dates_match:
                # Extract first date from list
                dates_str = dates_match.group(1)
                date_match = self.re.search(r'(\d{4}-\d{2}-\d{2})', dates_str)
                if date_match:
                    date = date_match.group(1)

            if article and date:
                return f"""{{
  "queries": [
    {{
      "cypher": "MATCH (c:Component) WHERE c.component_id ENDS WITH 'art_{article}' MATCH (c)-[:HAS_VERSION]->(v:CTV) WHERE v.date_start <= date('{date}') AND (v.date_end IS NULL OR v.date_end > date('{date}')) MATCH (v)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit) RETURN c.component_id AS component_id, c.component_type AS component_type, t.full_text AS text, {{version: v.version_number, start: toString(v.date_start), end: toString(v.date_end)}} AS version_info LIMIT 3",
      "params": {{}},
      "description": "Point-in-time query for Article {article} at {date}"
    }}
  ]
}}"""
            else:
                return '{"queries": []}'

        # Information extraction - check for the actual query in the prompt
        if "analyze the following query" in prompt_lower:
            # The actual query is usually after "Query: " in the prompt
            article = self._extract_article_number(prompt)
            date = self._extract_date(prompt)

            # Determine intent
            intent = "semantic"
            if article and date:
                intent = "point_in_time"
            elif "amendment" in prompt_lower or "changed" in prompt_lower:
                intent = "provenance"

            return f"""{{
  "intent": "{intent}",
  "semantic_context": "Brazilian Constitution article query",
  "keywords": ["article", "{article if article else 'constitution'}", "legal"],
  "articles": [{f'"{article}"' if article else ''}],
  "dates": [{f'"{date}"' if date else ''}],
  "amendments": [],
  "hierarchical_refs": []
}}"""

        # Answer generation
        if "answer" in prompt_lower or "user question" in prompt_lower:
            # Extract the article number from the query
            article = self._extract_article_number(prompt)

            # Try to extract actual document content from the prompt
            # Look for **Content**: followed by text, stopping at instructions or other markers
            content_match = self.re.search(r'\*\*Content\*\*:\s*\n(.+?)(?:\n\n|\*\*Instructions|\[\.\.\.)', prompt, self.re.DOTALL)
            if not content_match:
                # Alternative: look for text between newlines after "Content"
                content_match = self.re.search(r'Content.*?:\s*\n(.+?)(?:\n\n|\*\*|Instructions)', prompt, self.re.DOTALL | self.re.IGNORECASE)

            if content_match:
                # Extract the document text snippet
                doc_text = content_match.group(1).strip()
                # Clean up: remove excessive whitespace, keep newlines
                doc_text = self.re.sub(r'\n\s+', ' ', doc_text)
                doc_text = self.re.sub(r'\s+', ' ', doc_text)
                # Limit length
                if len(doc_text) > 250:
                    doc_text = doc_text[:250] + '...'

                if article:
                    return f"According to the Brazilian Constitution, Article {article} states: \"{doc_text}\" This provision was in effect during the queried time period."
                else:
                    return f"According to the Brazilian Constitution: \"{doc_text}\" This provision addresses the legal matters raised in your query."
            else:
                # Fallback if we can't extract document content
                if article:
                    return f"Based on the Brazilian Constitution, Article {article} provides legal provisions as documented in the retrieved constitutional text."
                return "Based on the Brazilian Constitution, the retrieved articles provide relevant legal provisions."

        # Table detection
        if "table" in prompt_lower:
            return "No tables detected in the provided document."

        # Default response
        return "This is a mock response for testing the SAT-Graph-RAG architecture."


# Factory function
def get_llm_client(
    provider: Literal["openai", "anthropic", "ollama", "mock"] = "mock",
    **kwargs
) -> BaseLLM:
    """
    Get LLM client for specified provider.

    Args:
        provider: LLM provider ("openai", "anthropic", "ollama", "mock")
        **kwargs: Provider-specific arguments (model, api_key, etc.)

    Returns:
        BaseLLM instance

    Examples:
        # OpenAI
        llm = get_llm_client("openai", model="gpt-4")

        # Anthropic
        llm = get_llm_client("anthropic", model="claude-3-5-sonnet-20241022")

        # Ollama (local)
        llm = get_llm_client("ollama", model="llama3.1")

        # Mock (for testing)
        llm = get_llm_client("mock")
    """
    providers = {
        "openai": OpenAILLM,
        "anthropic": AnthropicLLM,
        "ollama": OllamaLLM,
        "mock": MockLLM
    }

    if provider not in providers:
        raise ValueError(f"Unknown provider: {provider}. Choose from: {list(providers.keys())}")

    return providers[provider](**kwargs)


# Convenience wrapper for compatibility with existing code
def alternative_llm_response(
    document_text: str,
    prompt: str,
    provider: str = "mock",
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis.",
    **kwargs
) -> str:
    """
    Drop-in replacement for qwen_response() using alternative LLMs.

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        provider: LLM provider ("openai", "anthropic", "ollama", "mock")
        temperature: Sampling temperature
        system_prompt: System prompt
        **kwargs: Provider-specific arguments

    Returns:
        Model response text
    """
    llm = get_llm_client(provider, **kwargs)
    return llm.complete(prompt, document_text, temperature, system_prompt)


if __name__ == "__main__":
    """Test alternative LLMs."""
    print("="*80)
    print("TESTING ALTERNATIVE LLM IMPLEMENTATIONS")
    print("="*80)

    test_prompt = "Summarize the main point of this article."
    test_document = "Article 5: All persons are equal before the law."

    # Test Mock (always works)
    print("\n1. Testing Mock LLM:")
    print("-"*80)
    try:
        llm = get_llm_client("mock")
        response = llm.complete(test_prompt, test_document)
        print(f"Response: {response[:200]}")
        print("✅ Mock LLM works!")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test OpenAI (if API key available)
    print("\n2. Testing OpenAI:")
    print("-"*80)
    try:
        llm = get_llm_client("openai", model="gpt-3.5-turbo")
        response = llm.complete(test_prompt, test_document, temperature=0.3)
        print(f"Response: {response}")
        print("✅ OpenAI works!")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("   Set OPENAI_API_KEY in .env to use OpenAI")

    # Test Anthropic (if API key available)
    print("\n3. Testing Anthropic:")
    print("-"*80)
    try:
        llm = get_llm_client("anthropic")
        response = llm.complete(test_prompt, test_document, temperature=0.3)
        print(f"Response: {response}")
        print("✅ Anthropic works!")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("   Set ANTHROPIC_API_KEY in .env to use Anthropic")

    # Test Ollama (if running)
    print("\n4. Testing Ollama:")
    print("-"*80)
    try:
        llm = get_llm_client("ollama", model="llama3.1")
        response = llm.complete(test_prompt, test_document, temperature=0.3)
        print(f"Response: {response}")
        print("✅ Ollama works!")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("   Install and run Ollama: brew install ollama && ollama serve && ollama pull llama3.1")

    print("\n" + "="*80)
    print("Test complete! Use working provider for SAT-Graph-RAG testing.")
    print("="*80)
