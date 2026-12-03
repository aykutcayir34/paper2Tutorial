"""Unit tests for paper2tutorial.llm providers, structured parsing, and factory."""

from __future__ import annotations

import ast
import builtins

import pytest
from pydantic import BaseModel, Field

from paper2tutorial.config import DurationConfig, LLMConfig
from paper2tutorial.exceptions import LLMError
from paper2tutorial.llm import (
    AnthropicProvider,
    BaseLLMProvider,
    GeminiProvider,
    MockLLMProvider,
    OpenAIProvider,
    create_llm_provider,
)
from paper2tutorial.llm.base import extract_json_payload
from paper2tutorial.models import PaperAnalysis, Storyboard


class _TinySchema(BaseModel):
    topic: str
    score: int = Field(ge=1, le=10)


class _ScriptedProvider(BaseLLMProvider):
    """Test helper provider returning pre-scripted responses sequentially."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(LLMConfig(provider="mock"))
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        self.calls.append(
            {"prompt": prompt, "system_prompt": system_prompt, "temperature": temperature}
        )
        if not self._responses:
            raise AssertionError("No scripted responses left.")
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# BaseLLMProvider JSON fence extraction & retry validation tests
# ---------------------------------------------------------------------------


def test_extract_json_payload_strips_fences_and_prose() -> None:
    fenced = 'Here is your output:\n```json\n{"topic": "Attention", "score": 9}\n```\nDone!'
    assert extract_json_payload(fenced) == '{"topic": "Attention", "score": 9}'

    prose_wrapped = 'Sure! {"topic": "Diffusion", "score": 8} Hope this helps.'
    assert extract_json_payload(prose_wrapped) == '{"topic": "Diffusion", "score": 8}'

    with pytest.raises(ValueError, match="empty"):
        extract_json_payload("   ")


def test_base_provider_generate_structured_handles_fences() -> None:
    provider = _ScriptedProvider(['```json\n{"topic": "Transformers", "score": 10}\n```'])
    result = provider.generate_structured("Analyze topic", _TinySchema)
    assert isinstance(result, _TinySchema)
    assert result.topic == "Transformers"
    assert result.score == 10
    assert len(provider.calls) == 1


def test_base_provider_generate_structured_retries_once_on_invalid_json() -> None:
    provider = _ScriptedProvider(
        [
            '{"topic": "Broken", "score": 99}',  # fails Pydantic le=10 validation
            '{"topic": "Fixed", "score": 7}',    # valid on retry
        ]
    )
    result = provider.generate_structured("Score this", _TinySchema)
    assert result.topic == "Fixed"
    assert result.score == 7
    assert len(provider.calls) == 2
    assert "Validation Error" in str(provider.calls[1]["prompt"])


def test_base_provider_generate_structured_raises_after_failed_retry() -> None:
    provider = _ScriptedProvider(["not json at all", "still {broken json"])
    with pytest.raises(LLMError, match="after retry"):
        provider.generate_structured("Score this", _TinySchema)
    assert len(provider.calls) == 2


# ---------------------------------------------------------------------------
# MockLLMProvider tests (PaperAnalysis, Storyboard TR/EN, text & Manim)
# ---------------------------------------------------------------------------


def test_mock_provider_paper_analysis_en_extracts_context() -> None:
    provider = MockLLMProvider()
    prompt = """
Language: en
Title: Sparse Flash Attention for Long Sequences
Authors: Jane Doe, John Smith

## 1. Sparse Routing
## 2. Kernel Fusion

Key formula:
$$S = \\frac{QK^T}{\\sqrt{d_k}} + M_{\\text{sparse}}$$
"""
    analysis = provider.generate_structured(prompt, PaperAnalysis)
    assert isinstance(analysis, PaperAnalysis)
    assert analysis.title == "Sparse Flash Attention for Long Sequences"
    assert analysis.authors == ["Jane Doe", "John Smith"]
    assert len(analysis.key_equations) >= 3
    assert any("M_{\\text{sparse}}" in step.latex for step in analysis.key_equations)
    assert any("Sparse Routing" in step for step in analysis.methodology_steps)

    # Verify graph integrity on both architecture & flowchart diagrams
    for diagram in (analysis.architecture_diagram, analysis.flowchart_diagram):
        node_ids = {n.id for n in diagram.nodes}
        assert len(node_ids) >= 5
        assert len(diagram.edges) >= 4
        for edge in diagram.edges:
            assert edge.source in node_ids
            assert edge.target in node_ids

    assert len(analysis.benchmark_metrics) >= 3
    assert any(m.is_ours for m in analysis.benchmark_metrics)
    assert len(analysis.key_takeaways) >= 3


def test_mock_provider_paper_analysis_tr() -> None:
    provider = MockLLMProvider()
    prompt = "Dil: tr\nTitle: Dikkat Mekanizmaları ile Hızlı Öğrenme\n"
    analysis = provider.generate_structured(prompt, PaperAnalysis)
    assert analysis.title == "Dikkat Mekanizmaları ile Hızlı Öğrenme"
    assert len(analysis.key_equations) >= 3
    # Turkish wording check
    assert any(
        token in analysis.one_line_hook.lower()
        for token in ("mimari", "dikkat", "paralel", "bağlam")
    )


@pytest.mark.parametrize(
    ("language", "narration_mode", "target_sec"),
    [
        ("tr", "voice", 300.0),
        ("tr", "text", 240.0),
        ("en", "voice", 360.0),
        ("en", "voice_and_text", 420.0),
    ],
)
def test_mock_provider_storyboard_budget_and_visual_diversity(
    language: str,
    narration_mode: str,
    target_sec: float,
) -> None:
    provider = MockLLMProvider()
    prompt = (
        f"Language: {language}\n"
        f"narration_mode: {narration_mode}\n"
        f"target_duration_sec: {target_sec}\n"
        "Title: Attention Is All You Need\n"
    )
    sb = provider.generate_structured(prompt, Storyboard)
    assert isinstance(sb, Storyboard)
    assert sb.language == language
    assert sb.narration_mode == narration_mode
    assert len(sb.scenes) == 8
    assert sb.total_target_duration_sec == pytest.approx(target_sec, abs=0.5)

    visual_types = {scene.visual_type for scene in sb.scenes}
    expected_types = {
        "title_card",
        "concept_diagram",
        "flowchart",
        "architecture",
        "math_derivation",
        "bar_chart",
        "summary",
    }
    assert expected_types.issubset(visual_types)

    # Verify estimated narration duration genuinely lands within 180-600s and near target_sec
    dur_cfg = DurationConfig(target_sec=target_sec)
    wpm = dur_cfg.effective_wpm(language, narration_mode)  # type: ignore[arg-type]
    estimated_sec = (sb.total_word_count / wpm) * 60.0 + len(sb.scenes) * dur_cfg.scene_padding_sec
    assert 180.0 <= estimated_sec <= 600.0
    assert abs(estimated_sec - target_sec) <= target_sec * 0.2

    # Ensure every scene has captions, key points, and non-empty narration
    for scene in sb.scenes:
        assert scene.word_count >= 12
        assert len(scene.on_screen_captions) >= 1
        assert len(scene.key_points) >= 2


def test_mock_provider_text_manim_expand_compress() -> None:
    provider = MockLLMProvider()

    # Manim code generation produces valid Python syntax
    code = provider.generate_text(
        "Generate Manim Python code with class AttentionDemoScene(Scene) and construct(self)."
    )
    assert "class AttentionDemoScene(Scene):" in code
    ast.parse(code)

    # Compression shortens passage cleanly
    long_passage = (
        "Narration: "
        + "Self-attention connects every token directly to every other token in a sequence. This eliminates sequential bottlenecks and enables massive GPU parallelism. Multi-head projections learn complementary subspaces across syntax and semantics. Residual connections and layer normalization keep deep transformer stacks stable. Finally, scaled dot products prevent gradient vanishing inside the softmax layer."
        + "\nPlease compress this narration to around 25 words."
    )
    compressed = provider.generate_text(long_passage)
    assert 10 <= len(compressed.split()) <= 32

    # Expansion lengthens short passage
    short_prompt = (
        "Language: tr\n"
        "Narration: Öz-dikkat mekanizması tüm kelimeleri paralel olarak bağlar.\n"
        "Lütfen anlatımı yaklaşık 45 kelime olacak şekilde genişlet."
    )
    expanded = provider.generate_text(short_prompt)
    assert len(expanded.split()) >= 35


# ---------------------------------------------------------------------------
# Factory & missing API key / optional SDK error handling tests
# ---------------------------------------------------------------------------


def test_create_llm_provider_dispatch_and_missing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_prov = create_llm_provider(LLMConfig(provider="mock"))
    assert isinstance(mock_prov, MockLLMProvider)

    # Clear API keys and ensure clear LLMError is raised
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_KEY_ENV", raising=False)

    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        create_llm_provider(LLMConfig(provider="gemini"))

    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        create_llm_provider(LLMConfig(provider="openai"))

    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        create_llm_provider(LLMConfig(provider="anthropic"))

    with pytest.raises(LLMError, match="CUSTOM_KEY_ENV"):
        create_llm_provider(LLMConfig(provider="gemini", api_key_env="CUSTOM_KEY_ENV"))

    # Local OpenAI-compatible base_url should instantiate without OPENAI_API_KEY
    local_openai = create_llm_provider(
        LLMConfig(provider="openai", base_url="http://localhost:11434/v1")
    )
    assert isinstance(local_openai, OpenAIProvider)

    # With API keys present, all providers instantiate cleanly without importing optional SDKs
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")

    assert isinstance(create_llm_provider(LLMConfig(provider="gemini")), GeminiProvider)
    assert isinstance(create_llm_provider(LLMConfig(provider="openai")), OpenAIProvider)
    assert isinstance(create_llm_provider(LLMConfig(provider="anthropic")), AnthropicProvider)


def test_lazy_sdk_missing_raises_helpful_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")

    real_import = builtins.__import__

    def blocked_import(name: str, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name in {"google", "google.genai", "openai", "anthropic"} or name.startswith("google."):
            raise ImportError(f"Simulated missing package: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(LLMError, match="google-genai"):
        GeminiProvider(LLMConfig(provider="gemini")).generate_text("hello")

    with pytest.raises(LLMError, match="openai"):
        OpenAIProvider(LLMConfig(provider="openai")).generate_text("hello")

    with pytest.raises(LLMError, match="anthropic"):
        AnthropicProvider(LLMConfig(provider="anthropic")).generate_text("hello")
