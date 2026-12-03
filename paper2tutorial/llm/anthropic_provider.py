"""Anthropic Claude LLM provider using the official anthropic SDK."""

from __future__ import annotations

import os
from typing import Any

from paper2tutorial.config import LLMConfig
from paper2tutorial.exceptions import LLMError
from paper2tutorial.llm.base import BaseLLMProvider


class AnthropicProvider(BaseLLMProvider):
    """LLM provider backed by Anthropic Claude via the ``anthropic`` SDK (lazy imported)."""

    DEFAULT_API_KEY_ENV = "ANTHROPIC_API_KEY"

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        env_var = config.api_key_env or self.DEFAULT_API_KEY_ENV
        api_key = os.environ.get(env_var, "").strip()
        if not api_key:
            raise LLMError(
                f"Anthropic API key not found. Please set the '{env_var}' environment variable "
                "or switch to provider='mock' for offline demo/testing."
            )
        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily import ``anthropic`` and instantiate a cached client."""
        try:
            import anthropic  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMError(
                "The 'anthropic' package is required for AnthropicProvider. "
                "Install it with: pip install 'paper2tutorial[anthropic]' (or pip install anthropic)."
            ) from exc

        if self._client is None:
            kwargs: dict[str, Any] = {"api_key": self._api_key}
            if self.config.base_url:
                kwargs["base_url"] = self.config.base_url
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        """Generate text with Anthropic Messages API."""
        client = self._get_client()
        temp = self.config.temperature if temperature is None else temperature

        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.config.max_tokens,
            "temperature": temp,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt.strip():
            request_kwargs["system"] = system_prompt.strip()

        try:
            response = client.messages.create(**request_kwargs)
        except Exception as exc:
            raise LLMError(f"Anthropic API request failed (model={self.model}): {exc}") from exc

        content_blocks = getattr(response, "content", None) or []
        parts = [
            str(getattr(block, "text", ""))
            for block in content_blocks
            if getattr(block, "type", "") == "text" or hasattr(block, "text")
        ]
        result = "\n".join(p for p in parts if p).strip()
        if not result:
            raise LLMError(f"Anthropic returned an empty response (model={self.model}).")
        return result
