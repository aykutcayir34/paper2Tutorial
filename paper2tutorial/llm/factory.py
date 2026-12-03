"""Factory for instantiating configured LLM providers."""

from __future__ import annotations

from paper2tutorial.config import LLMConfig
from paper2tutorial.exceptions import LLMError
from paper2tutorial.llm.anthropic_provider import AnthropicProvider
from paper2tutorial.llm.base import BaseLLMProvider
from paper2tutorial.llm.gemini_provider import GeminiProvider
from paper2tutorial.llm.mock_provider import MockLLMProvider
from paper2tutorial.llm.openai_provider import OpenAIProvider


def create_llm_provider(config: LLMConfig) -> BaseLLMProvider:
    """Instantiate the LLM provider specified by ``config.provider``.

    Args:
        config: ``LLMConfig`` specifying provider name, model, API key env var, etc.

    Returns:
        Concrete ``BaseLLMProvider`` implementation.

    Raises:
        LLMError: If the provider name is unknown or required credentials are missing.
    """
    provider = config.provider.lower().strip()
    if provider == "mock":
        return MockLLMProvider(config)
    if provider == "gemini":
        return GeminiProvider(config)
    if provider == "openai":
        return OpenAIProvider(config)
    if provider == "anthropic":
        return AnthropicProvider(config)
    raise LLMError(
        f"Unsupported LLM provider '{config.provider}'. "
        "Supported providers: 'gemini', 'openai', 'anthropic', 'mock'."
    )
