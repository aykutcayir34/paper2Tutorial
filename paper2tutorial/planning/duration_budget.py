"""Duration budgeting utilities ensuring 3-10 minute (180-600s) tutorial pacing."""

from __future__ import annotations

from typing import Literal, Optional

from paper2tutorial.config import DurationConfig
from paper2tutorial.exceptions import DurationBudgetError
from paper2tutorial.models import Language, NarrationMode

BoundStatus = Literal["ok", "too_short", "too_long"]


class DurationBudgeter:
    """Computes word budgets, scene allocations, and duration bound checks."""

    def __init__(
        self,
        duration_config: DurationConfig,
        language: Language,
        narration_mode: NarrationMode,
    ) -> None:
        self.duration_config = duration_config
        self.language = language
        self.narration_mode = narration_mode

    @property
    def wpm(self) -> float:
        """Effective words-per-minute rate for the configured language and narration mode."""
        return self.duration_config.effective_wpm(self.language, self.narration_mode)

    def estimate_duration_sec(self, text: str) -> float:
        """Estimate narration or reading duration in seconds from word count and effective WPM."""
        words = text.split()
        if not words:
            return 0.0
        return round((len(words) / self.wpm) * 60.0, 3)

    def target_word_count(self, duration_sec: float) -> int:
        """Convert a target duration in seconds into an approximate word count."""
        if duration_sec <= 0:
            return 0
        return max(1, round((duration_sec / 60.0) * self.wpm))

    def allocate_scene_durations(
        self,
        num_scenes: int,
        weights: Optional[list[float]] = None,
    ) -> list[float]:
        """Allocate per-scene narration durations summing to target_sec - num_scenes * padding."""
        if num_scenes <= 0:
            raise ValueError("num_scenes must be a positive integer.")

        total_padding = num_scenes * self.duration_config.scene_padding_sec
        available_sec = self.duration_config.target_sec - total_padding
        if available_sec <= 0:
            raise DurationBudgetError(
                f"Target duration ({self.duration_config.target_sec}s) is too small for "
                f"{num_scenes} scenes with {self.duration_config.scene_padding_sec}s padding each."
            )

        if weights is None:
            resolved_weights = [1.0] * num_scenes
        else:
            if len(weights) != num_scenes:
                raise ValueError(
                    f"Length of weights ({len(weights)}) must match num_scenes ({num_scenes})."
                )
            if any(w <= 0 for w in weights):
                raise ValueError("All scene weights must be strictly positive.")
            resolved_weights = list(weights)

        weight_sum = sum(resolved_weights)
        raw_allocations = [(w / weight_sum) * available_sec for w in resolved_weights]
        rounded = [round(val, 3) for val in raw_allocations]

        # Correct rounding drift on the largest scene so the total matches available_sec exactly.
        target_sum = round(available_sec, 3)
        drift = round(target_sum - sum(rounded), 3)
        if drift != 0.0:
            max_idx = max(range(num_scenes), key=lambda i: rounded[i])
            rounded[max_idx] = round(rounded[max_idx] + drift, 3)

        return rounded

    def estimate_total_duration_sec(self, scene_texts: list[str]) -> float:
        """Estimate total video duration including per-scene padding."""
        total = sum(
            self.estimate_duration_sec(text) + self.duration_config.scene_padding_sec
            for text in scene_texts
        )
        return round(total, 3)

    def check_bounds(self, total_sec: float) -> BoundStatus:
        """Check whether a total duration lies within [min_sec, max_sec]."""
        if total_sec < self.duration_config.min_sec:
            return "too_short"
        if total_sec > self.duration_config.max_sec:
            return "too_long"
        return "ok"
