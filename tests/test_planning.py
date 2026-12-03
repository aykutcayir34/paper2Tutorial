"""Unit tests for PaperAnalyzer, DurationBudgeter, StoryboardPlanner, and caption chunking."""

from __future__ import annotations

import math
import re
from typing import Optional, TypeVar

import pytest
from pydantic import BaseModel

from paper2tutorial.analysis import PaperAnalyzer
from paper2tutorial.config import DurationConfig, PipelineConfig
from paper2tutorial.models import (
    ArchitectureDiagramSpec,
    ArchitectureEdge,
    ArchitectureNode,
    MathStep,
    MetricBar,
    PaperAnalysis,
    PaperDocument,
    PaperSection,
    SceneSpec,
    Storyboard,
)
from paper2tutorial.planning import DurationBudgeter, StoryboardPlanner, split_into_captions

T = TypeVar("T", bound=BaseModel)


def _make_words(count: int, prefix: str = "concept") -> str:
    """Create readable sentence-structured filler text with an exact word count."""
    words: list[str] = []
    for idx in range(1, count + 1):
        token = f"{prefix}{idx}"
        if idx % 10 == 0 or idx == count:
            token += "."
        words.append(token)
    return " ".join(words)


def _sample_analysis() -> PaperAnalysis:
    return PaperAnalysis(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer"],
        one_line_hook="Recurrence can be replaced entirely by parallel self-attention.",
        problem_statement="RNNs process tokens sequentially, bottlenecking training and long-range memory.",
        core_intuition="Every token attends directly to every other token in O(1) path length.",
        methodology_steps=[
            "Token embedding and positional encoding",
            "Scaled dot-product self-attention",
            "Multi-head projection and residual layer norm",
            "Encoder-decoder cross-attention decoding",
        ],
        flowchart_diagram=ArchitectureDiagramSpec(
            title="Transformer Workflow",
            layout="horizontal",
            nodes=[
                ArchitectureNode(id="in", label="Tokens", category="input", layer=0),
                ArchitectureNode(id="attn", label="Self-Attention", category="math", layer=1),
                ArchitectureNode(id="out", label="Logits", category="output", layer=2),
            ],
            edges=[
                ArchitectureEdge(source="in", target="attn", label="Q, K, V"),
                ArchitectureEdge(source="attn", target="out", label="FFN"),
            ],
            highlight_sequence=["in", "attn", "out"],
        ),
        architecture_diagram=ArchitectureDiagramSpec(
            title="Encoder-Decoder Architecture",
            layout="layered",
            nodes=[
                ArchitectureNode(id="enc", label="Encoder Stack", category="model", layer=0),
                ArchitectureNode(id="dec", label="Decoder Stack", category="model", layer=1),
            ],
            edges=[ArchitectureEdge(source="enc", target="dec", label="Memory")],
            highlight_sequence=["enc", "dec"],
        ),
        key_equations=[
            MathStep(
                latex=r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
                plain_text="Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V",
                explanation="Scales dot products to avoid vanishing softmax gradients.",
                highlight_terms=["QK^T", r"\sqrt{d_k}"],
            )
        ],
        results_summary="Achieves 28.4 BLEU on WMT14 En-De with lower training cost.",
        benchmark_metrics=[
            MetricBar(label="ByteNet", value=23.75, unit="BLEU", is_ours=False),
            MetricBar(label="ConvS2S", value=25.16, unit="BLEU", is_ours=False),
            MetricBar(label="Transformer", value=28.4, unit="BLEU", is_ours=True),
        ],
        limitations=["Quadratic memory complexity with sequence length."],
        key_takeaways=["Parallel self-attention replaces recurrence.", "Scales cleanly across GPUs."],
    )


class FakeLLM:
    """Lightweight deterministic fake LLM implementing BaseLLMProvider contract."""

    def __init__(self, words_per_scene: int = 100, honor_text_rewrite: bool = True) -> None:
        self.words_per_scene = words_per_scene
        self.honor_text_rewrite = honor_text_rewrite
        self.generate_text_calls: list[str] = []
        self.generate_structured_calls: list[str] = []

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
    ) -> str:
        self.generate_text_calls.append(prompt)
        if not self.honor_text_rewrite:
            return "Too short unchanged."

        match = re.search(r"(\d+)\s*(?:words|kelime)", prompt, re.IGNORECASE)
        target_words = int(match.group(1)) if match else 80
        return _make_words(max(8, target_words), prefix="revised")

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str = "",
    ) -> T:
        self.generate_structured_calls.append(prompt)
        if response_model is PaperAnalysis:
            # Deliberately omit title, authors, and equations to test enrichment fallback.
            return PaperAnalysis(  # type: ignore[return-value]
                title="",
                authors=[],
                one_line_hook="Direct attention beats recurrence.",
                problem_statement="Sequential bottlenecks slow training.",
                core_intuition="All-to-all token routing.",
            )

        if response_model is Storyboard:
            visual_types = [
                ("scene_01", "title_card", "Introduction"),
                ("scene_02", "concept_diagram", "Problem & Core Intuition"),
                ("scene_03", "flowchart", "Method Pipeline"),
                ("scene_04", "architecture", "System Architecture"),
                ("scene_05", "math_derivation", "Key Formulation"),
                ("scene_06", "bar_chart", "Benchmark Results"),
                ("scene_07", "summary", "Key Takeaways"),
            ]
            scenes = [
                SceneSpec(
                    scene_id=sid,
                    index=idx,
                    title=title,
                    visual_type=vtype,  # type: ignore[arg-type]
                    narration_text=_make_words(self.words_per_scene, prefix=sid),
                    key_points=[f"Point A for {title}", f"Point B for {title}"],
                    target_duration_sec=40.0,
                )
                for idx, (sid, vtype, title) in enumerate(visual_types)
            ]
            return Storyboard(  # type: ignore[return-value]
                paper_title="Attention Is All You Need",
                scenes=scenes,
            )

        raise AssertionError(f"Unexpected response_model: {response_model}")


class TestDurationBudgeter:
    def test_wpm_differs_by_language_and_narration_mode(self) -> None:
        cfg = DurationConfig()
        tr_voice = DurationBudgeter(cfg, language="tr", narration_mode="voice")
        tr_text = DurationBudgeter(cfg, language="tr", narration_mode="text")
        en_voice = DurationBudgeter(cfg, language="en", narration_mode="voice")
        en_text = DurationBudgeter(cfg, language="en", narration_mode="text")
        en_both = DurationBudgeter(cfg, language="en", narration_mode="voice_and_text")

        assert tr_voice.wpm == cfg.speaking_wpm_tr == 130.0
        assert tr_text.wpm == cfg.reading_wpm_tr == 145.0
        assert en_voice.wpm == cfg.speaking_wpm_en == 150.0
        assert en_text.wpm == cfg.reading_wpm_en == 165.0
        assert en_both.wpm == cfg.speaking_wpm_en == 150.0

        sample = _make_words(150)
        assert math.isclose(en_voice.estimate_duration_sec(sample), 60.0, abs_tol=1e-3)
        assert en_text.estimate_duration_sec(sample) < en_voice.estimate_duration_sec(sample)
        assert tr_voice.estimate_duration_sec(sample) > en_voice.estimate_duration_sec(sample)
        assert en_voice.estimate_duration_sec("   ") == 0.0

    def test_target_word_count(self) -> None:
        cfg = DurationConfig()
        budgeter = DurationBudgeter(cfg, language="en", narration_mode="voice")
        assert budgeter.target_word_count(60.0) == 150
        assert budgeter.target_word_count(0.0) == 0

    def test_allocate_scene_durations_exact_sum(self) -> None:
        cfg = DurationConfig(target_sec=300.0, scene_padding_sec=0.8)
        budgeter = DurationBudgeter(cfg, language="tr", narration_mode="voice")

        weights = [0.65, 1.15, 1.25, 1.35, 1.45, 1.15, 0.90]
        allocated = budgeter.allocate_scene_durations(len(weights), weights=weights)
        expected_total = 300.0 - len(weights) * 0.8

        assert len(allocated) == len(weights)
        assert all(d > 0 for d in allocated)
        assert math.isclose(sum(allocated), expected_total, abs_tol=1e-3)
        # Highest weight should get largest duration.
        assert allocated[4] == max(allocated)

    def test_check_bounds(self) -> None:
        cfg = DurationConfig(min_sec=180.0, target_sec=300.0, max_sec=600.0)
        budgeter = DurationBudgeter(cfg, language="en", narration_mode="voice")

        assert budgeter.check_bounds(179.9) == "too_short"
        assert budgeter.check_bounds(180.0) == "ok"
        assert budgeter.check_bounds(320.0) == "ok"
        assert budgeter.check_bounds(600.0) == "ok"
        assert budgeter.check_bounds(600.1) == "too_long"


class TestCaptionsAndAnalyzer:
    def test_split_into_captions_handles_abbreviations_and_long_sentences(self) -> None:
        text = (
            "Vaswani et al. introduced scaled attention with factor 0.125. "
            "This mechanism compares every query vector against every key vector across the full "
            "sequence simultaneously so parallel hardware can process long contexts efficiently."
        )
        chunks = split_into_captions(text, max_words_per_caption=12)
        assert len(chunks) >= 3
        assert all(len(c.split()) <= 12 for c in chunks)
        assert "et al." in chunks[0]
        assert split_into_captions("   ") == []

    def test_paper_analyzer_truncates_and_enriches_missing_fields(self) -> None:
        long_text = "word " * 12_000
        paper = PaperDocument(
            title="Deep Residual Learning",
            authors=["Kaiming He", "Xiangyu Zhang"],
            abstract="Skip connections ease training of very deep networks.",
            sections=[
                PaperSection(heading="Introduction", content=long_text[:10_000]),
                PaperSection(heading="Method", content=long_text[:10_000], equations=["y = F(x) + x"]),
                PaperSection(heading="Appendix", content=long_text[:10_000]),
            ],
            equations=["y = F(x, W) + x"],
            source_type="markdown",
            source_ref="resnet.md",
            raw_text=long_text,
        )
        analyzer = PaperAnalyzer(FakeLLM(), max_input_chars=6_000)
        digest = analyzer.build_paper_digest(paper)
        assert len(digest) <= 6_500
        assert "Deep Residual Learning" in digest
        assert "y = F(x, W) + x" in digest

        analysis = analyzer.analyze(paper, language="en")
        assert analysis.title == "Deep Residual Learning"
        assert analysis.authors == ["Kaiming He", "Xiangyu Zhang"]
        assert len(analysis.key_equations) >= 1
        assert len(analysis.flowchart_diagram.nodes) >= 2
        assert len(analysis.architecture_diagram.nodes) >= 2


class TestStoryboardPlanner:
    def test_create_storyboard_within_bounds_and_populates_captions(self) -> None:
        config = PipelineConfig(
            language="en",
            narration_mode="text",
            duration=DurationConfig(min_sec=180.0, target_sec=300.0, max_sec=600.0),
        )
        # 7 scenes * 115 words = 805 words @ 165 WPM -> ~292.7s + 5.6s padding = ~298.3s
        planner = StoryboardPlanner(FakeLLM(words_per_scene=115), config)
        storyboard = planner.create_storyboard(_sample_analysis())

        assert 6 <= len(storyboard.scenes) <= 10
        assert 180.0 <= storyboard.total_target_duration_sec <= 600.0
        assert storyboard.narration_mode == "text"
        for scene in storyboard.scenes:
            assert len(scene.on_screen_captions) >= 1
        # Visual specs should be attached from PaperAnalysis when missing.
        by_type = {s.visual_type: s for s in storyboard.scenes}
        assert by_type["flowchart"].diagram is not None
        assert by_type["architecture"].diagram is not None
        assert len(by_type["math_derivation"].equations) >= 1
        assert len(by_type["bar_chart"].metrics) >= 1

    def test_create_storyboard_expands_when_initially_too_short(self) -> None:
        config = PipelineConfig(
            language="tr",
            narration_mode="voice",
            duration=DurationConfig(min_sec=180.0, target_sec=300.0, max_sec=600.0),
        )
        fake_llm = FakeLLM(words_per_scene=25)  # ~86s initially -> too short!
        planner = StoryboardPlanner(fake_llm, config)
        storyboard = planner.create_storyboard(_sample_analysis())

        assert len(fake_llm.generate_text_calls) >= 1
        assert 180.0 <= storyboard.total_target_duration_sec <= 600.0

    def test_create_storyboard_compresses_when_initially_too_long(self) -> None:
        config = PipelineConfig(
            language="en",
            narration_mode="voice_and_text",
            duration=DurationConfig(min_sec=180.0, target_sec=300.0, max_sec=600.0),
        )
        fake_llm = FakeLLM(words_per_scene=320)  # ~896s initially -> too long!
        planner = StoryboardPlanner(fake_llm, config)
        storyboard = planner.create_storyboard(_sample_analysis())

        assert len(fake_llm.generate_text_calls) >= 1
        assert 180.0 <= storyboard.total_target_duration_sec <= 600.0

    def test_rebalance_storyboard_ok_returns_no_changes(self) -> None:
        config = PipelineConfig(
            language="en",
            narration_mode="voice",
            duration=DurationConfig(min_sec=180.0, target_sec=300.0, max_sec=600.0),
        )
        planner = StoryboardPlanner(FakeLLM(words_per_scene=105), config)
        storyboard = planner.create_storyboard(_sample_analysis())

        actuals = {s.scene_id: 42.0 for s in storyboard.scenes}  # 7 * 42.8 = 299.6s -> ok
        updated, modified = planner.rebalance_storyboard(storyboard, actuals)

        assert modified == []
        assert updated.total_effective_duration_sec == pytest.approx(7 * 42.8, abs=0.05)

    def test_rebalance_storyboard_too_short_expands_candidates(self) -> None:
        config = PipelineConfig(
            language="tr",
            narration_mode="voice",
            duration=DurationConfig(min_sec=180.0, target_sec=300.0, max_sec=600.0),
        )
        fake_llm = FakeLLM(words_per_scene=105)
        planner = StoryboardPlanner(fake_llm, config)
        storyboard = planner.create_storyboard(_sample_analysis())

        # Measured actual durations sum to 7 * (18 + 0.8) = 131.6s (< 180s).
        actuals = {s.scene_id: 18.0 for s in storyboard.scenes}
        orig_words = {s.scene_id: s.word_count for s in storyboard.scenes}

        updated, modified = planner.rebalance_storyboard(storyboard, actuals)

        assert len(modified) >= 1
        for sid in modified:
            new_scene = next(s for s in updated.scenes if s.scene_id == sid)
            assert new_scene.word_count > orig_words[sid]
            assert new_scene.actual_audio_duration_sec is None
            assert len(new_scene.on_screen_captions) >= 1
        assert updated.total_effective_duration_sec >= 180.0

    def test_rebalance_storyboard_too_long_trims_candidates(self) -> None:
        config = PipelineConfig(
            language="en",
            narration_mode="voice",
            duration=DurationConfig(min_sec=180.0, target_sec=300.0, max_sec=600.0),
        )
        fake_llm = FakeLLM(words_per_scene=110)
        planner = StoryboardPlanner(fake_llm, config)
        storyboard = planner.create_storyboard(_sample_analysis())

        # Measured actual durations sum to 7 * (105 + 0.8) = 740.6s (> 600s).
        actuals = {s.scene_id: 105.0 for s in storyboard.scenes}
        orig_words = {s.scene_id: s.word_count for s in storyboard.scenes}

        updated, modified = planner.rebalance_storyboard(storyboard, actuals)

        assert len(modified) >= 1
        for sid in modified:
            new_scene = next(s for s in updated.scenes if s.scene_id == sid)
            assert new_scene.word_count < orig_words[sid]
            assert new_scene.actual_audio_duration_sec is None
        assert updated.total_effective_duration_sec <= 600.0
