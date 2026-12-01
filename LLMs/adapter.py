"""
LLM Adapter for SAT-Graph-RAG

Provides drop-in replacements for Qwen functions using alternative LLMs.
This allows testing the full SAT-Graph-RAG architecture without access to Qwen servers.

Usage:
    # In your code, replace:
    from LLMs.config import qwen_thinking_response

    # With:
    from LLMs.adapter import qwen_thinking_response

    # Or configure the provider:
    from LLMs.adapter import configure_llm_provider
    configure_llm_provider("openai", model="gpt-4")  # or "anthropic", "ollama", "mock"
"""

import os
from typing import Optional
from LLMs.alternative_llms import get_llm_client, BaseLLM


# Global LLM client
_llm_client: Optional[BaseLLM] = None
_provider: str = "mock"  # Default to mock for testing


def configure_llm_provider(
    provider: str = "mock",
    **kwargs
):
    """
    Configure which LLM provider to use.

    Args:
        provider: "openai", "anthropic", "ollama", or "mock"
        **kwargs: Provider-specific arguments (model, api_key, etc.)

    Examples:
        # Use OpenAI
        configure_llm_provider("openai", model="gpt-4", api_key="sk-...")

        # Use Anthropic Claude
        configure_llm_provider("anthropic", model="claude-3-5-sonnet-20241022")

        # Use local Ollama
        configure_llm_provider("ollama", model="llama3.1")

        # Use mock (for testing architecture)
        configure_llm_provider("mock")
    """
    global _llm_client, _provider

    print(f"🔧 Configuring LLM provider: {provider}")

    _llm_client = get_llm_client(provider, **kwargs)
    _provider = provider

    print(f"✅ LLM provider configured: {provider}")


def get_llm() -> BaseLLM:
    """Get configured LLM client (initializes Mock if not configured)."""
    global _llm_client, _provider

    if _llm_client is None:
        print(f"⚠️  No LLM configured, using Mock LLM for testing")
        configure_llm_provider("mock")

    return _llm_client


# Drop-in replacements for qwen functions
def qwen_thinking_response(
    document_text: str,
    prompt: str,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Drop-in replacement for qwen_thinking_response() using configured LLM.

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        temperature: Sampling temperature (0.0-1.0)
        system_prompt: System prompt

    Returns:
        Model response text
    """
    llm = get_llm()
    return llm.complete(prompt, document_text, temperature, system_prompt)


def qwen_instruct_response(
    document_text: str,
    prompt: str,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Drop-in replacement for qwen_instruct_response() using configured LLM.

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        temperature: Sampling temperature (0.0-1.0)
        system_prompt: System prompt

    Returns:
        Model response text
    """
    llm = get_llm()
    return llm.complete(prompt, document_text, temperature, system_prompt)


def qwen_response(
    document_text: str,
    prompt: str,
    model: str = None,
    model_url: str = None,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Drop-in replacement for generic qwen_response() using configured LLM.

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        model: Ignored (for compatibility)
        model_url: Ignored (for compatibility)
        temperature: float = 0.7,
        system_prompt: System prompt

    Returns:
        Model response text
    """
    llm = get_llm()
    return llm.complete(prompt, document_text, temperature, system_prompt)


def gigachat_response(
    text: str,
    prompt: str,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Drop-in replacement for gigachat_response() using configured LLM.

    Args:
        text: Document text to process (Gigachat calls it 'text' instead of 'document_text')
        prompt: User prompt/question
        temperature: Sampling temperature (0.0-1.0)
        system_prompt: System prompt

    Returns:
        Model response text
    """
    llm = get_llm()
    return llm.complete(prompt, text, temperature, system_prompt)


# For compatibility with original imports
def load_llm_secrets(secrets_file: str = "secrets.yaml"):
    """
    Compatibility function - returns dummy config.

    When using alternative LLMs, configure via configure_llm_provider() instead.
    """
    print("⚠️  load_llm_secrets() called - using alternative LLM provider instead")
    return {
        _provider: {
            "model": f"{_provider} configured via adapter",
            "note": "Using LLMs/adapter.py with alternative provider"
        }
    }


if __name__ == "__main__":
    """Test adapter."""
    print("="*80)
    print("TESTING LLM ADAPTER")
    print("="*80)

    test_document = "Article 5: All persons are equal before the law."
    test_prompt = "What is the main principle in this article?"

    # Test with Mock (default)
    print("\n1. Testing with Mock LLM (default):")
    print("-"*80)
    response = qwen_thinking_response(test_document, test_prompt, temperature=0.3)
    print(f"Response: {response}")
    print("✅ Mock adapter works!")

    # Test configuration change
    print("\n2. Testing provider configuration:")
    print("-"*80)
    print("Current provider:", _provider)

    # Try to configure OpenAI (will work if API key set)
    try:
        configure_llm_provider("openai", model="gpt-3.5-turbo")
        response = qwen_instruct_response("", "Test", temperature=0.1)
        print(f"OpenAI response: {response[:100]}...")
        print("✅ OpenAI adapter works!")
    except Exception as e:
        print(f"⚠️  OpenAI not available: {e}")
        print("   Reverting to Mock LLM")
        configure_llm_provider("mock")

    print("\n" + "="*80)
    print("Adapter test complete!")
    print("="*80)
    print("\nTo use in your code:")
    print("  from LLMs.adapter import qwen_thinking_response, configure_llm_provider")
    print("  configure_llm_provider('mock')  # or 'openai', 'anthropic', 'ollama'")
    print("  response = qwen_thinking_response(document, prompt)")
