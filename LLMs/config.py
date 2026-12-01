"""
LLM Configuration and Client Functions

Securely loads LLM secrets and provides helper functions for Qwen and Gigachat models.
Based on supervisor's implementation.
"""

from pathlib import Path
from typing import Dict, Any
import uuid
import yaml
import requests
from openai import OpenAI


# Global secrets cache
_secrets_cache = None


def load_llm_secrets(secrets_file: str = "secrets.yaml") -> Dict[str, Any]:
    """
    Load LLM secrets from YAML configuration file.

    Args:
        secrets_file: Name of secrets file (default: secrets.yaml)

    Returns:
        Dictionary containing all LLM configurations

    Raises:
        FileNotFoundError: If secrets file doesn't exist
        yaml.YAMLError: If YAML parsing fails
    """
    global _secrets_cache

    if _secrets_cache is not None:
        return _secrets_cache

    secrets_path = Path(__file__).parent / secrets_file

    if not secrets_path.exists():
        raise FileNotFoundError(
            f"Secrets file not found: {secrets_path}\n"
            f"Please copy secrets.yaml.template to secrets.yaml and fill in your credentials."
        )

    with open(secrets_path, 'r', encoding='utf-8') as f:
        _secrets_cache = yaml.safe_load(f)

    return _secrets_cache


# ============================================================================
# GIGACHAT FUNCTIONS
# ============================================================================

def get_gigachat_access_token(gigachat_auth: str, token_url: str) -> str:
    """
    Get access token for Gigachat API using OAuth2.

    Args:
        gigachat_auth: Base64 encoded authorization string
        token_url: OAuth token endpoint URL

    Returns:
        Access token string
    """
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "RqUID": str(uuid.uuid4()),
        "Authorization": gigachat_auth,
    }

    data = {"scope": "GIGACHAT_API_B2B"}

    token_resp = requests.post(token_url, headers=headers, data=data, verify=False)
    access_token = token_resp.json()["access_token"]
    return access_token


def gigachat_response(text: str, prompt: str, model: str = None) -> str:
    """
    Get response from Gigachat model.

    Args:
        text: Document text to process
        prompt: User prompt/question
        model: Model name (default: from secrets.yaml)

    Returns:
        Model response text

    Raises:
        RuntimeError: If API request fails
    """
    secrets = load_llm_secrets()
    config = secrets['gigachat_max']

    if model is None:
        model = config['model']

    token_url = config['token_url']
    url_chat = config['chat_url']
    gigachat_auth = config['authorization_data']

    access_token = get_gigachat_access_token(gigachat_auth, token_url)

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt
            },
            {
                "role": "user",
                "content": f"Text: {text}"
            },
        ]
    }

    headers_chat = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {access_token}",
    }

    response = requests.post(url_chat, json=payload, headers=headers_chat, verify=False)
    if response.status_code != 200:
        raise RuntimeError(f"GigaChat HTTP {response.status_code}: {response.text}")

    data = response.json()

    if "error" in data:
        raise RuntimeError(f"GigaChat API error: {data['error']}")

    return data['choices'][0]["message"]["content"]


# ============================================================================
# QWEN FUNCTIONS
# ============================================================================

def qwen_response(
    document_text: str,
    prompt: str,
    model: str = None,
    model_url: str = None,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Get response from Qwen model.

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        model: Model name (default: qwen_thinking from secrets.yaml)
        model_url: Model API URL (default: from secrets.yaml)
        temperature: Sampling temperature (default: 0.7)
        system_prompt: System prompt (default: legal specialist)

    Returns:
        Model response text
    """
    secrets = load_llm_secrets()

    # Default to qwen_thinking if not specified
    if model is None or model_url is None:
        config = secrets['qwen_thinking']
        if model is None:
            model = config['model']
        if model_url is None:
            model_url = config['model_url']

    # Use api_key from secrets if available, otherwise fall back to "EMPTY"
    api_key = "EMPTY"
    for cfg in secrets.values():
        if isinstance(cfg, dict) and cfg.get('model_url') == model_url:
            api_key = cfg.get('api_key', 'EMPTY')
            break

    client = OpenAI(base_url=model_url, api_key=api_key)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": prompt},
    ]
    # Only append document_text as a separate message when there is actual content;
    # an empty message confuses the model into ignoring the context in the prompt.
    if document_text and document_text.strip():
        messages.append({"role": "user", "content": f"Document text:\n{document_text}"})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        extra_body={"enable_thinking": True},
    )

    content = response.choices[0].message.content or ""
    # Strip <think>...</think> blocks produced by the thinking model
    import re
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


def qwen_thinking_response(
    document_text: str,
    prompt: str,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Get response from Qwen Thinking model, with automatic fallback to Qwen Instruct.

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        temperature: Sampling temperature (default: 0.7)
        system_prompt: System prompt (default: legal specialist)

    Returns:
        Model response text
    """
    secrets = load_llm_secrets()
    config = secrets['qwen_thinking']

    for key in ['qwen_thinking', 'qwen_instruct', 'qwen_8b']:
        try:
            cfg = secrets[key]
            return qwen_response(
                document_text=document_text,
                prompt=prompt,
                model=cfg['model'],
                model_url=cfg['model_url'],
                temperature=temperature,
                system_prompt=system_prompt
            )
        except Exception:
            continue
    raise RuntimeError("All Qwen models unavailable (8777, 8999, 8000)")


def qwen_8b_response(
    document_text: str,
    prompt: str,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Get response from Qwen 8B model (fast, lightweight).

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        temperature: Sampling temperature (default: 0.7)
        system_prompt: System prompt (default: legal specialist)

    Returns:
        Model response text
    """
    secrets = load_llm_secrets()
    config = secrets['qwen_8b']

    return qwen_response(
        document_text=document_text,
        prompt=prompt,
        model=config['model'],
        model_url=config['model_url'],
        temperature=temperature,
        system_prompt=system_prompt
    )


def qwen_instruct_response(
    document_text: str,
    prompt: str,
    temperature: float = 0.7,
    system_prompt: str = "You are a specialist in legal document analysis."
) -> str:
    """
    Get response from Qwen Instruct model.

    Args:
        document_text: Document text to process
        prompt: User prompt/question
        temperature: Sampling temperature (default: 0.7)
        system_prompt: System prompt (default: legal specialist)

    Returns:
        Model response text
    """
    secrets = load_llm_secrets()
    config = secrets['qwen_instruct']

    return qwen_response(
        document_text=document_text,
        prompt=prompt,
        model=config['model'],
        model_url=config['model_url'],
        temperature=temperature,
        system_prompt=system_prompt
    )


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    # Test loading secrets
    try:
        secrets = load_llm_secrets()
        print("Successfully loaded LLM secrets:")
        for model_name, config in secrets.items():
            print(f"\n{model_name}:")
            # Mask sensitive values
            for key, value in config.items():
                if key in ['client_secret', 'authorization_data', 'api_key']:
                    print(f"  {key}: {'*' * 10} (masked)")
                else:
                    print(f"  {key}: {value}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
