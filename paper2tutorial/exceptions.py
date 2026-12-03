"""Custom exception hierarchy for paper2Tutorial."""


class Paper2TutorialError(Exception):
    """Base exception for all paper2Tutorial errors."""


class IngestionError(Paper2TutorialError):
    """Raised when loading or parsing a paper fails."""


class LLMError(Paper2TutorialError):
    """Raised when an LLM provider call fails or returns invalid output."""


class DurationBudgetError(Paper2TutorialError):
    """Raised when a storyboard cannot satisfy the configured duration bounds."""


class TTSError(Paper2TutorialError):
    """Raised when speech synthesis or timing extraction fails."""


class AnimationRenderError(Paper2TutorialError):
    """Raised when Manim scene generation or rendering fails."""


class UnsafeCodeError(AnimationRenderError):
    """Raised when generated Manim Python code fails AST safety validation."""


class CompositionError(Paper2TutorialError):
    """Raised when FFmpeg composition or ffprobe verification fails."""
