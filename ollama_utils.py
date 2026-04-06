"""Utilities for interacting with Ollama local models."""

import ollama
from typing import List, Dict, Any, Optional
from config import OLLAMA_BASE_URL


def check_ollama_connection() -> bool:
    """Check if Ollama API is accessible."""
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        client.list()
        return True
    except Exception:
        return False


def list_models() -> List[Dict[str, Any]]:
    """List all available Ollama models."""
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        models = client.list()
        return models.get("models", [])
    except Exception as e:
        print(f"Error listing models: {e}")
        return []


def pull_model(model_name: str) -> bool:
    """Pull a model from Ollama registry."""
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        client.pull(model_name)
        return True
    except Exception as e:
        print(f"Error pulling model {model_name}: {e}")
        return False


def generate_response(
    prompt: str,
    model: str = "llama3.2",
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 500
) -> str:
    """Generate a response using Ollama model."""
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = client.chat(
            model=model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        )

        return response["message"]["content"]
    except Exception as e:
        return f"Error generating response: {e}"


def get_model_info(model_name: str) -> Optional[Dict[str, Any]]:
    """Get information about a specific model."""
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        return client.show(model_name)
    except Exception:
        return None