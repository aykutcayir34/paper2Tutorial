"""OpenAI and OpenAI-compatible (Ollama, vLLM, etc.) LLM provider."""

from __future__ import annotations

import os
from typing import Any

from paper2tutorial.config import LLMConfig
from paper2tutorial.exceptions import LLMError
from paper2tutorial.llm.base import BaseLLMProvider


class OpenAIProvider(BaseLLMProvider):
    """LLM provider backed by the ``openai`` SDK with optional custom ``base_url``."""

    DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        env_var = config.api_key_env or self.DEFAULT_API_KEY_ENV
        api_key = os.environ.get(env_var, "").strip()

        if not api_key:
            # Local OpenAI-compatible servers (e.g., Ollama / vLLM) often accept any placeholder key
            if config.base_url and not config.api_key_env:
                api_key = "local-no-key"
            else:
                raise LLMError(
                    f"OpenAI API key not found. Please set the '{env_var}' environment variable "
                    "or configure a local OpenAI-compatible 'base_url'."
                )

        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily import ``openai`` and create a cached client instance."""
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMError(
                "The 'openai' package is required for OpenAIProvider. "
                "Install it with: pip install 'paper2tutorial[openai]' (or pip install openai)."
            ) from exc

        if self._client is None:
            kwargs: dict[str, Any] = {"api_key": self._api_key}
            if self.config.base_url:
                kwargs["base_url"] = self.config.base_url
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        """Generate a chat completion via OpenAI or an OpenAI-compatible endpoint."""
        client = self._get_client()
        temp = self.config.temperature if temperature is None else temperature

        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temp,
                max_tokens=self.config.max_tokens,
            )
        except Exception as exc:
            raise LLMError(f"OpenAI API request failed (model={self.model}): {exc}") from exc

        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMError(f"OpenAI returned no choices (model={self.model}).")

        content = getattr(choices[0].message, "content", None)
        if not content:
            raise LLMError(f"OpenAI returned empty message content (model={self.model}).")
        return str(content).strip()
