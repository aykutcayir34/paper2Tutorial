"""Comprehensive unit tests for the paper2tutorial.animation engine."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import pytest

from paper2tutorial.animation import (
    THEMES,
    ManimCodeGenerator,
    SceneRenderer,
    ThemePalette,
    generate_template_script,
    get_theme,
    has_latex_installed,
    latex_to_readable_text,
    sanitize_latex,
    validate_manim_code,
)
from paper2tutorial.animation.primitives import (
    CaptionOverlayManager,
    fit_to_box,
    wrap_text_str,
)
from paper2tutorial.config import AnimationConfig, LLMConfig, PipelineConfig
from paper2tutorial.exceptions import UnsafeCodeError
from paper2tutorial.models import (
    ArchitectureDiagramSpec,
    ArchitectureEdge,
    ArchitectureNode,
    AudioArtifact,
    MathStep,
    MetricBar,
    SceneSpec,
    Storyboard,
    ThemeName,
    VisualType,
    WordTiming,
)

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _sample_scene(
    visual_type: VisualType = "flowchart",
    scene_id: str = "scene_01",
    index: int = 0,
    empty_structured: bool = False,
) -> SceneSpec:
    diagram = None
    equations: list[MathStep] = []
    metrics: list[MetricBar] = []

    if not empty_structured:
        if visual_type in ("flowchart", "architecture", "custom_manim"):
            diagram = ArchitectureDiagramSpec(
                title="Attention Pipeline",
                layout="layered" if visual_type == "architecture" else "horizontal",
                nodes=[
                    ArchitectureNode(id="qkv", label="Input Tokens", sublabel="Embedding + PE", category="input", layer=0),
                    ArchitectureNode(id="attn", label="Multi-Head Attention", sublabel="Scaled Dot-Product", category="model", layer=1),
                    ArchitectureNode(id="ffn", label="Feed-Forward", sublabel="GELU + Residual", category="math", layer=2),
                    ArchitectureNode(id="out", label="Logits Output", sublabel="Softmax", category="output", layer=3),
                ],
                edges=[
                    ArchitectureEdge(source="qkv", target="attn", label="Q, K, V"),
                    ArchitectureEdge(source="attn", target="ffn", label="Context"),
                    ArchitectureEdge(source="ffn", target="out", label="Prob"),
                ],
                highlight_sequence=["qkv", "attn", "out"],
            )
        if visual_type in ("math_derivation", "custom_manim"):
            equations = [
                MathStep(
                    latex=r"\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
                    plain_text="Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V",
                    explanation="Sorgu ve anahtar vektörlerinin çarpımı √d_k ile ölçeklenir.",
                ),
                MathStep(
                    latex=r"$$L(\theta) = -\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})$$",
                    plain_text="L(θ) = -∑ log P(x_t | x_<t)",
                    explanation="Model bir sonraki token olasılığını maksimize eder.",
                ),
            ]
        if visual_type == "bar_chart":
            metrics = [
                MetricBar(label="RNN Baseline", value=24.6, unit=" BLEU", is_ours=False),
                MetricBar(label="ConvS2S", value=25.2, unit=" BLEU", is_ours=False),
                MetricBar(label="Transformer (Ours)", value=28.4, unit=" BLEU", is_ours=True),
            ]

    return SceneSpec(
        scene_id=scene_id,
        index=index,
        title='Dikkat Mekanizması: "Attention" & Öz-Dikkat',
        visual_type=visual_type,
        narration_text=(
            "Bu sahnede Transformer mimarisinin temelini oluşturan ölçekli nokta çarpımı "
            "dikkat mekanizmasını adım adım inceliyoruz. Türkçe karakterler ş, ğ, ü, ö, ç, İ."
        ),
        on_screen_captions=[
            "Transformer paralel dikkat ile dizileri işler.",
            "Ölçekleme faktörü gradyan kararlılığını korur.",
        ],
        key_points=(
            []
            if empty_structured
            else [
                "Paralel işleme ile RNN darboğazını ortadan kaldırır.",
                "Uzun menzilli bağımlılıkları O(1) yol uzunluğunda yakalar.",
                "Çoklu dikkat başlıkları farklı alt-uzayları öğrenir.",
                "WMT14 EN-DE kıyaslamasında 28.4 BLEU skoruna ulaşır.",
            ]
        ),
        equations=equations,
        diagram=diagram,
        metrics=metrics,
        target_duration_sec=12.0,
        visual_notes="Vaswani et al., NeurIPS 2017",
    )


class _DummyLLM:
    """Minimal LLM stub implementing BaseLLMProvider.generate_text."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
    ) -> str:
        self.calls.append((prompt, system_prompt))
        if not self._responses:
            raise RuntimeError("No more stubbed LLM responses.")
        return self._responses.pop(0)


VALID_CUSTOM_MANIM = """```python
from manim import *
from paper2tutorial.animation.primitives import CaptionOverlayManager, wrapped_text

class TutorialScene(Scene):
    def construct(self):
        self.camera.background_color = "#0F172A"
        title = wrapped_text("Custom Neural Scene", font_size=32)
        self.play(FadeIn(title), run_time=1.0)
        self.wait(1.0)
```"""


# ---------------------------------------------------------------------------
# 1. Themes
# ---------------------------------------------------------------------------


def test_themes_palettes_and_get_theme() -> None:
    expected_themes: list[ThemeName] = ["3b1b_dark", "academic_light", "midnight_neon"]
    assert set(THEMES.keys()) == set(expected_themes)

    color_fields = [
        "background",
        "surface",
        "primary",
        "secondary",
        "accent",
        "text",
        "muted_text",
        "math_color",
        "highlight",
        "success",
        "caption_bg",
        "caption_text",
    ]

    for name in expected_themes:
        palette = get_theme(name)
        assert isinstance(palette, ThemePalette)
        for field in color_fields:
            val = getattr(palette, field)
            assert HEX_COLOR_RE.match(val), f"{name}.{field}={val} is not a valid hex color"
        assert palette.font_name
        for cat in ("input", "process", "model", "math", "output", "decision", "unknown"):
            assert HEX_COLOR_RE.match(palette.category_color(cat))

    assert get_theme("3b1b_dark").background == "#0F172A"
    assert get_theme("academic_light").background == "#F8FAFC"
    assert get_theme("midnight_neon").background == "#09090B"

    with pytest.raises(ValueError, match="Unknown theme"):
        get_theme("nonexistent_theme")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. LaTeX Utilities
# ---------------------------------------------------------------------------


def test_has_latex_installed_detection() -> None:
    with patch("shutil.which", side_effect=lambda cmd: f"/usr/bin/{cmd}"):
        assert has_latex_installed() is True
    with patch("shutil.which", side_effect=lambda cmd: "/usr/bin/pdflatex" if cmd == "pdflatex" else None):
        assert has_latex_installed() is False


def test_sanitize_latex_normalizes_delimiters_unicode_and_percent() -> None:
    raw = r"$$ \alpha × \beta → ∑ θ_i + 95% - 10\% $$"
    sanitized = sanitize_latex(raw)
    assert not sanitized.startswith("$")
    assert not sanitized.endswith("$")
    assert r"\times" in sanitized
    assert r"\rightarrow" in sanitized
    assert r"\sum" in sanitized
    assert r"\theta" in sanitized
    assert r"95\%" in sanitized
    assert r"10\%" in sanitized
    assert r"10\\%" not in sanitized

    bracketed = r"\[\begin{equation} y = Wx + b \label{eq:lin} \end{equation}\]"
    assert sanitize_latex(bracketed) == "y = Wx + b"


def test_latex_to_readable_text_fallback() -> None:
    assert latex_to_readable_text(r"\frac{QK^T}{\sqrt{d_k}}") == "QK^T / sqrt(d_k)"
    readable = latex_to_readable_text(r"$$\sum_{i=1}^{N} \alpha_i \cdot x_i \rightarrow \theta$$")
    assert "∑" in readable
    assert "α" in readable
    assert "→" in readable
    assert "θ" in readable
    assert "\\" not in readable


# ---------------------------------------------------------------------------
# 3. Primitives pure-Python helpers
# ---------------------------------------------------------------------------


def test_wrap_text_str_and_fit_to_box() -> None:
    turkish = (
        "Ölçekli nokta çarpımı dikkat mekanizması çok uzun dizilerde paralel hesaplama "
        "imkânı sunarak eğitim süresini dramatik biçimde azaltır."
    )
    wrapped = wrap_text_str(turkish, max_chars=36, max_lines=2)
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert lines[-1].endswith("…")

    class _FakeMob:
        def __init__(self, width: float, height: float) -> None:
            self.width = width
            self.height = height
            self.scaled_by: list[float] = []

        def scale(self, factor: float) -> "_FakeMob":
            self.width *= factor
            self.height *= factor
            self.scaled_by.append(factor)
            return self

    small = _FakeMob(2.0, 1.0)
    fit_to_box(small, max_width=5.0, max_height=3.0)
    assert small.scaled_by == []

    oversized = _FakeMob(20.0, 4.0)
    fit_to_box(oversized, max_width=10.0, max_height=3.0)
    assert pytest.approx(oversized.width, rel=1e-5) == 10.0
    assert oversized.height <= 3.0


def test_caption_overlay_manager_segment_lookup() -> None:
    mgr = CaptionOverlayManager(
        scene=SimpleNamespace(),
        caption_segments=[
            {"text": "Second", "start_sec": 3.0, "end_sec": 6.0},
            {"text": "First", "start_sec": 0.0, "end_sec": 3.0},
            {"text": "   ", "start_sec": 6.0, "end_sec": 7.0},
        ],
        enabled=True,
    )
    assert len(mgr.segments) == 2
    assert mgr.segments[0]["text"] == "First"
    assert mgr._segment_index_at(0.5) == 0
    assert mgr._segment_index_at(3.1) == 1
    assert mgr._segment_index_at(8.0) == 1


# ---------------------------------------------------------------------------
# 4. AST Safety Validator & LLM Codegen
# ---------------------------------------------------------------------------


def test_validate_manim_code_accepts_valid_script() -> None:
    code = """
from manim import *
import math

class TutorialScene(Scene):
    def construct(self):
        c = Circle()
        self.play(Create(c), run_time=1.0)
"""
    validate_manim_code(code)


@pytest.mark.parametrize(
    "unsafe_code,expected_substr",
    [
        ("import os\nclass TutorialScene(Scene):\n    def construct(self): os.system('ls')", "Forbidden import"),
        ("import subprocess\nclass TutorialScene(Scene):\n    def construct(self): pass", "Forbidden import"),
        ("from pathlib import Path\nclass TutorialScene(Scene):\n    def construct(self): pass", "Forbidden import-from"),
        ("import requests\nclass TutorialScene(Scene):\n    def construct(self): pass", "Forbidden import"),
        ("from manim import *\nclass TutorialScene(Scene):\n    def construct(self): eval('1+1')", "Forbidden function call"),
        ("from manim import *\nclass TutorialScene(Scene):\n    def construct(self): exec('x=1')", "Forbidden function call"),
        ("from manim import *\nclass TutorialScene(Scene):\n    def construct(self): open('/etc/passwd')", "Forbidden function call"),
        ("from manim import *\nclass TutorialScene(Scene):\n    def construct(self): __import__('os')", "Forbidden function call"),
        ("from manim import *\nclass TutorialScene(Scene):\n    def construct(self): x.system('whoami')", "Forbidden attribute call"),
        ("from manim import *\nclass TutorialScene(Scene):\n    def construct(self): x.popen('id')", "Forbidden attribute call"),
        ("from manim import *\nclass TutorialScene(Scene):\n    def construct(self): ().__class__.__subclasses__()", "Forbidden attribute access"),
        ("from manim import *\nclass WrongName(Scene):\n    def construct(self): pass", "TutorialScene"),
        ("class TutorialScene(Scene)\n    def construct(self): pass", "Syntax error"),
    ],
)
def test_validate_manim_code_rejects_unsafe_or_invalid_scripts(
    unsafe_code: str, expected_substr: str
) -> None:
    with pytest.raises(UnsafeCodeError, match=expected_substr):
        validate_manim_code(unsafe_code)


def test_manim_code_generator_strips_fences_and_repairs() -> None:
    cfg = PipelineConfig(llm=LLMConfig(provider="gemini"))
    llm = _DummyLLM([VALID_CUSTOM_MANIM, VALID_CUSTOM_MANIM])
    gen = ManimCodeGenerator(llm=llm, config=cfg)
    scene = _sample_scene("math_derivation")

    code = gen.generate_scene_code(
        scene=scene,
        duration_sec=10.0,
        show_captions=True,
        caption_segments=[WordTiming(text="Step 1", start_sec=0.0, end_sec=5.0)],
    )
    assert "```" not in code
    validate_manim_code(code)

    repaired = gen.repair_scene_code(
        code=code,
        error_traceback="ValueError: bad mobject",
        scene=scene,
        duration_sec=10.0,
    )
    validate_manim_code(repaired)
    assert "ValueError: bad mobject" in llm.calls[1][0]


# ---------------------------------------------------------------------------
# 5. Deterministic Scene Templates (all visual types + caption modes + empty edge cases)
# ---------------------------------------------------------------------------


ALL_VISUAL_TYPES: list[VisualType] = [
    "title_card",
    "flowchart",
    "architecture",
    "math_derivation",
    "bar_chart",
    "concept_diagram",
    "summary",
    "custom_manim",
]


@pytest.mark.parametrize("visual_type", ALL_VISUAL_TYPES)
@pytest.mark.parametrize("show_captions", [False, True])
def test_generate_template_script_all_visual_types_valid_ast(
    visual_type: VisualType, show_captions: bool
) -> None:
    scene = _sample_scene(visual_type=visual_type)
    segments = (
        [
            WordTiming(text="İlk altyazı segmenti.", start_sec=0.0, end_sec=4.0),
            WordTiming(text="İkinci altyazı segmenti.", start_sec=4.0, end_sec=8.5),
        ]
        if show_captions
        else None
    )

    script = generate_template_script(
        scene=scene,
        duration_sec=8.5,
        theme="3b1b_dark",
        show_captions=show_captions,
        caption_segments=segments,
    )

    # Every generated script must be valid Python and pass AST safety validation
    ast.parse(script)
    validate_manim_code(script)
    assert "class TutorialScene(Scene):" in script
    assert "CaptionOverlayManager" in script
    assert "finish_to(self.duration_sec)" in script


@pytest.mark.parametrize("visual_type", ALL_VISUAL_TYPES)
def test_generate_template_script_handles_empty_structured_fields_gracefully(
    visual_type: VisualType,
) -> None:
    scene = _sample_scene(visual_type=visual_type, empty_structured=True)
    script = generate_template_script(
        scene=scene,
        duration_sec=6.0,
        theme="academic_light",
        show_captions=True,
        caption_segments=None,
    )
    ast.parse(script)
    validate_manim_code(script)
    assert '"theme": "academic_light"' in script
    assert '"show_captions": true' in script


# ---------------------------------------------------------------------------
# 6. SceneRenderer caching, fallback, self-healing, and parallel ordering
# ---------------------------------------------------------------------------


def _make_fake_subprocess(fail_count: int = 0):
    """Build a fake subprocess.run that creates a dummy .mp4 after optional initial failures."""
    state = {"calls": 0}

    def _fake_run(cmd, **kwargs):
        state["calls"] += 1
        if state["calls"] <= fail_count:
            return SimpleNamespace(returncode=1, stdout="", stderr="ManimRenderMockError: boom")
        media_dir = Path(cmd[cmd.index("--media_dir") + 1])
        out_name = cmd[cmd.index("--output_file") + 1]
        out_dir = media_dir / "videos" / "scene" / "720p30"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / out_name).write_bytes(b"\x00\x00\x00\x18ftypmp42mockvideo")
        return SimpleNamespace(returncode=0, stdout="rendered ok", stderr="")

    return _fake_run, state


def test_scene_renderer_template_mode_and_cache_hit(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        animation=AnimationConfig(mode="template", quality="low", fps=24, theme="midnight_neon"),
        cache_dir=str(tmp_path / "cache"),
        resume=True,
    )
    renderer = SceneRenderer(config=cfg)
    scene = _sample_scene("bar_chart", scene_id="s_chart")

    key1 = renderer.compute_cache_key(scene, 10.0, False, [])
    key2 = renderer.compute_cache_key(scene, 10.0, True, [])
    assert key1 != key2

    fake_run, state = _make_fake_subprocess(fail_count=0)
    with patch("paper2tutorial.animation.renderer.subprocess.run", side_effect=fake_run):
        res1 = renderer.render_scene(scene, duration_sec=10.0, output_dir=tmp_path / "out1")
        assert res1.cache_hit is False
        assert res1.used_fallback is False
        assert Path(res1.video_path).is_file()
        assert state["calls"] == 1

        # Second render with resume=True should hit SHA256 cache without invoking subprocess
        res2 = renderer.render_scene(scene, duration_sec=10.0, output_dir=tmp_path / "out2")
        assert res2.cache_hit is True
        assert Path(res2.video_path).is_file()
        assert state["calls"] == 1


def test_scene_renderer_hybrid_self_healing_repair_succeeds(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        llm=LLMConfig(provider="gemini"),
        animation=AnimationConfig(mode="hybrid", max_retries=2),
        cache_dir=str(tmp_path / "cache"),
    )
    llm = _DummyLLM([VALID_CUSTOM_MANIM, VALID_CUSTOM_MANIM])
    renderer = SceneRenderer(config=cfg, llm=llm)
    scene = _sample_scene("math_derivation", scene_id="s_math")

    # Fail once on initial LLM render, succeed on repair attempt 1
    fake_run, state = _make_fake_subprocess(fail_count=1)
    with patch("paper2tutorial.animation.renderer.subprocess.run", side_effect=fake_run):
        res = renderer.render_scene(scene, duration_sec=9.0, output_dir=tmp_path / "out")

    assert res.used_fallback is False
    assert res.retry_count == 1
    assert state["calls"] == 2
    assert len(llm.calls) == 2


def test_scene_renderer_hybrid_unsafe_code_falls_back_to_template(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        llm=LLMConfig(provider="gemini"),
        animation=AnimationConfig(mode="hybrid", max_retries=2),
        cache_dir=str(tmp_path / "cache"),
    )
    unsafe = "import os\nclass TutorialScene(Scene):\n    def construct(self): os.system('rm -rf /')"
    llm = _DummyLLM([unsafe, unsafe, unsafe])
    renderer = SceneRenderer(config=cfg, llm=llm)
    scene = _sample_scene("architecture", scene_id="s_arch")

    fake_run, state = _make_fake_subprocess(fail_count=0)
    with patch("paper2tutorial.animation.renderer.subprocess.run", side_effect=fake_run):
        res = renderer.render_scene(scene, duration_sec=11.0, output_dir=tmp_path / "out")

    assert res.used_fallback is True
    assert res.retry_count == 2
    assert state["calls"] == 1  # Only template fallback ran Manim subprocess
    assert Path(res.video_path).is_file()


def test_scene_renderer_render_all_preserves_storyboard_order(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        narration_mode="text",
        llm=LLMConfig(provider="mock"),
        animation=AnimationConfig(mode="hybrid", max_workers=3, quality="low"),
        cache_dir=str(tmp_path / "cache"),
    )
    renderer = SceneRenderer(config=cfg)
    scenes = [
        _sample_scene("title_card", scene_id="scene_01", index=0),
        _sample_scene("flowchart", scene_id="scene_02", index=1),
        _sample_scene("math_derivation", scene_id="scene_03", index=2),
        _sample_scene("summary", scene_id="scene_04", index=3),
    ]
    storyboard = Storyboard(
        paper_title="Attention Is All You Need",
        narration_mode="text",
        scenes=scenes,
    )
    audios = [
        AudioArtifact(
            scene_id=s.scene_id,
            duration_sec=6.0 + i,
            has_voice=False,
            caption_segments=[WordTiming(text=f"Caption {i}", start_sec=0.0, end_sec=5.0)],
        )
        for i, s in enumerate(scenes)
    ]

    fake_run, _ = _make_fake_subprocess(fail_count=0)
    with patch("paper2tutorial.animation.renderer.subprocess.run", side_effect=fake_run):
        rendered = renderer.render_all(storyboard, audios, output_dir=tmp_path / "scenes")

    assert [r.scene_id for r in rendered] == ["scene_01", "scene_02", "scene_03", "scene_04"]
    assert [r.duration_sec for r in rendered] == [6.0, 7.0, 8.0, 9.0]
    for r in rendered:
        assert Path(r.video_path).is_file()
        assert Path(r.manim_script_path).is_file()
        # Verify text mode enabled on-screen captions inside the generated script
        script_text = Path(r.manim_script_path).read_text(encoding="utf-8")
        assert '"show_captions": true' in script_text


@pytest.mark.skipif(
    importlib.util.find_spec("manim") is None,
    reason="manim is not installed in the current Python environment",
)
def test_real_manim_render_smoke(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        animation=AnimationConfig(mode="template", quality="low", fps=15),
        cache_dir=str(tmp_path / "cache"),
    )
    renderer = SceneRenderer(config=cfg)
    scene = _sample_scene("title_card", scene_id="smoke_real")
    rendered = renderer.render_scene(
        scene,
        duration_sec=2.5,
        output_dir=tmp_path / "real_out",
        show_captions=True,
        caption_segments=[WordTiming(text="Gerçek Manim testi.", start_sec=0.0, end_sec=2.5)],
    )
    assert Path(rendered.video_path).is_file()
    assert Path(rendered.video_path).stat().st_size > 1000
