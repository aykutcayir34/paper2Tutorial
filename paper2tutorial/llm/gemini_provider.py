"""Google Gemini LLM provider using the official google-genai SDK."""

from __future__ import annotations

import os
from typing import Any

from paper2tutorial.config import LLMConfig
from paper2tutorial.exceptions import LLMError
from paper2tutorial.llm.base import BaseLLMProvider


class GeminiProvider(BaseLLMProvider):
    """LLM provider backed by Google Gemini via ``google-genai`` (lazy imported)."""

    DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        env_var = config.api_key_env or self.DEFAULT_API_KEY_ENV
        api_key = os.environ.get(env_var, "").strip()
        if not api_key:
            raise LLMError(
                f"Gemini API key not found. Please set the '{env_var}' environment variable "
                "or switch to provider='mock' for offline demo/testing."
            )
        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> tuple[Any, Any]:
        """Lazily import ``google.genai`` and construct a cached client."""
        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMError(
                "The 'google-genai' package is required for GeminiProvider. "
                "Install it with: pip install 'paper2tutorial[gemini]' (or pip install google-genai)."
            ) from exc

        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client, types

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        """Generate text with Google Gemini."""
        client, types = self._get_client()
        temp = self.config.temperature if temperature is None else temperature

        config_kwargs: dict[str, Any] = {
            "temperature": temp,
            "max_output_tokens": self.config.max_tokens,
        }
        if system_prompt.strip():
            config_kwargs["system_instruction"] = system_prompt.strip()

        try:
            gen_config = types.GenerateContentConfig(**config_kwargs)
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=gen_config,
            )
        except Exception as exc:
            raise LLMError(f"Gemini API request failed (model={self.model}): {exc}") from exc

        text = getattr(response, "text", None)
        if not text:
            raise LLMError(f"Gemini returned an empty response (model={self.model}).")
        return str(text).strip()
