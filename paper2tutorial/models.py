"""Core Pydantic v2 data contracts shared across all pipeline stages."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Language = Literal["tr", "en"]
NarrationMode = Literal["voice", "text", "voice_and_text"]
RenderMode = Literal["hybrid", "template"]
QualityPreset = Literal["low", "medium", "high"]
ThemeName = Literal["3b1b_dark", "academic_light", "midnight_neon"]
VisualType = Literal[
    "title_card",
    "flowchart",
    "architecture",
    "math_derivation",
    "bar_chart",
    "concept_diagram",
    "summary",
    "custom_manim",
]


class PaperSection(BaseModel):
    """A logical section extracted from a paper."""

    heading: str
    content: str
    level: int = 1
    equations: list[str] = Field(default_factory=list)


class PaperDocument(BaseModel):
    """Normalized representation of an ingested AI research paper."""

    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    sections: list[PaperSection] = Field(default_factory=list)
    equations: list[str] = Field(default_factory=list)
    source_type: Literal["pdf", "arxiv", "markdown", "text"]
    source_ref: str
    raw_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def word_count(self) -> int:
        return len(self.raw_text.split())


class ArchitectureNode(BaseModel):
    """Node in a flowchart or neural architecture diagram."""

    id: str
    label: str
    sublabel: str = ""
    category: Literal["input", "process", "model", "math", "output", "decision"] = "process"
    layer: int = 0


class ArchitectureEdge(BaseModel):
    """Directed edge connecting two nodes in a diagram."""

    source: str
    target: str
    label: str = ""


class ArchitectureDiagramSpec(BaseModel):
    """Structured graph specification for flowchart or architecture scenes."""

    title: str = ""
    layout: Literal["horizontal", "vertical", "layered"] = "horizontal"
    nodes: list[ArchitectureNode] = Field(default_factory=list)
    edges: list[ArchitectureEdge] = Field(default_factory=list)
    highlight_sequence: list[str] = Field(default_factory=list)


class MathStep(BaseModel):
    """A single step in a mathematical derivation or formula explanation."""

    latex: str
    plain_text: str = ""
    explanation: str = ""
    highlight_terms: list[str] = Field(default_factory=list)


class MetricBar(BaseModel):
    """A quantitative benchmark or evaluation bar for chart visualization."""

    label: str
    value: float
    unit: str = ""
    is_ours: bool = False


class PaperAnalysis(BaseModel):
    """Structured pedagogical analysis of an AI paper produced by an LLM."""

    title: str
    authors: list[str] = Field(default_factory=list)
    one_line_hook: str
    problem_statement: str
    core_intuition: str
    methodology_steps: list[str] = Field(default_factory=list)
    architecture_diagram: ArchitectureDiagramSpec = Field(default_factory=ArchitectureDiagramSpec)
    flowchart_diagram: ArchitectureDiagramSpec = Field(default_factory=ArchitectureDiagramSpec)
    key_equations: list[MathStep] = Field(default_factory=list)
    results_summary: str = ""
    benchmark_metrics: list[MetricBar] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    key_takeaways: list[str] = Field(default_factory=list)


class SceneSpec(BaseModel):
    """Complete specification for a single animated tutorial scene."""

    scene_id: str
    index: int
    title: str
    visual_type: VisualType
    narration_text: str
    on_screen_captions: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    equations: list[MathStep] = Field(default_factory=list)
    diagram: Optional[ArchitectureDiagramSpec] = None
    metrics: list[MetricBar] = Field(default_factory=list)
    target_duration_sec: float = Field(gt=0)
    actual_audio_duration_sec: Optional[float] = None
    effective_duration_sec: Optional[float] = None
    visual_notes: str = ""
    custom_manim_code: Optional[str] = None

    @property
    def word_count(self) -> int:
        return len(self.narration_text.split())


class Storyboard(BaseModel):
    """Ordered sequence of scenes budgeted strictly within the 3-10 minute target window."""

    paper_title: str
    authors: list[str] = Field(default_factory=list)
    language: Language = "tr"
    narration_mode: NarrationMode = "voice"
    target_duration_sec: float = 300.0
    min_duration_sec: float = 180.0
    max_duration_sec: float = 600.0
    scenes: list[SceneSpec] = Field(default_factory=list)

    @property
    def total_target_duration_sec(self) -> float:
        return round(sum(scene.target_duration_sec for scene in self.scenes), 3)

    @property
    def total_effective_duration_sec(self) -> float:
        return round(
            sum(
                scene.effective_duration_sec
                if scene.effective_duration_sec is not None
                else scene.target_duration_sec
                for scene in self.scenes
            ),
            3,
        )

    @property
    def total_word_count(self) -> int:
        return sum(scene.word_count for scene in self.scenes)


class WordTiming(BaseModel):
    """A timestamped word or caption segment relative to a scene's start."""

    text: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)


class AudioArtifact(BaseModel):
    """Audio & subtitle timing artifact generated for a single scene."""

    scene_id: str
    audio_path: Optional[str] = None
    duration_sec: float = Field(gt=0)
    has_voice: bool = True
    word_timings: list[WordTiming] = Field(default_factory=list)
    caption_segments: list[WordTiming] = Field(default_factory=list)


class RenderedScene(BaseModel):
    """Output metadata of a rendered Manim scene video."""

    scene_id: str
    video_path: str
    duration_sec: float = Field(gt=0)
    used_fallback: bool = False
    retry_count: int = 0
    manim_script_path: str = ""
    cache_hit: bool = False


class PipelineResult(BaseModel):
    """Final manifest summary returned when a pipeline run completes."""

    work_dir: str
    final_video_path: str
    subtitles_path: Optional[str] = None
    manifest_path: str
    total_duration_sec: float
    language: Language
    narration_mode: NarrationMode
    scene_count: int
    scenes: list[RenderedScene] = Field(default_factory=list)
