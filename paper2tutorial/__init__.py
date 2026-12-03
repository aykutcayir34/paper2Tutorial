"""paper2Tutorial: AI research papers to 3-10 minute Manim-animated explainer videos."""

__version__ = "0.1.0"

from paper2tutorial.config import PipelineConfig
from paper2tutorial.models import (
    AudioArtifact,
    PaperAnalysis,
    PaperDocument,
    PipelineResult,
    RenderedScene,
    SceneSpec,
    Storyboard,
)

__all__ = [
    "__version__",
    "PipelineConfig",
    "PaperDocument",
    "PaperAnalysis",
    "SceneSpec",
    "Storyboard",
    "AudioArtifact",
    "RenderedScene",
    "PipelineResult",
]
