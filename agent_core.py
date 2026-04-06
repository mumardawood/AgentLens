"""Core LLM agent logic for AgentLens."""

from openai import OpenAI
from typing import Optional, List, Dict, Any
from config import OPENAI_API_KEY, OPENAI_MODEL, SYSTEM_PROMPT
from ollama_utils import generate_response as ollama_generate


class AgentCore:
    """Core agent for handling LLM interactions."""

    def __init__(self, provider: str = "openai"):
        """
        Initialize the agent.

        Args:
            provider: "openai" or "ollama"
        """
        self.provider = provider
        self.client = None

        if provider == "openai":
            if not OPENAI_API_KEY or OPENAI_API_KEY == "your-openai-api-key-here":
                raise ValueError("OpenAI API key not configured in .env")
            self.client = OpenAI(api_key=OPENAI_API_KEY)

    def chat(
        self,
        message: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 500
    ) -> str:
        """
        Send a chat message and get a response.

        Args:
            message: The user message
            model: Model to use (overrides default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            The model's response
        """
        if self.provider == "openai":
            return self._openai_chat(message, model, temperature, max_tokens)
        elif self.provider == "ollama":
            return self._ollama_chat(message, model, temperature, max_tokens)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def _openai_chat(
        self,
        message: str,
        model: Optional[str],
        temperature: float,
        max_tokens: int
    ) -> str:
        """Handle OpenAI API calls."""
        model = model or OPENAI_MODEL

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": message}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error: {str(e)}"

    def _ollama_chat(
        self,
        message: str,
        model: Optional[str],
        temperature: float,
        max_tokens: int
    ) -> str:
        """Handle Ollama API calls."""
        model = model or "llama3.2"
        return ollama_generate(
            prompt=message,
            model=model,
            system_prompt=SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=max_tokens
        )


def create_agent(provider: str = "openai") -> AgentCore:
    """Factory function to create an agent."""
    return AgentCore(provider=provider)