"""SilentTextTimingProvider for text-only silent videos and offline/deterministic testing."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from paper2tutorial.config import DurationConfig
from paper2tutorial.models import AudioArtifact, Language, NarrationMode
from paper2tutorial.tts.base import (
    BaseTTSProvider,
    build_proportional_timings,
    write_silent_wav,
)


class SilentTextTimingProvider(BaseTTSProvider):
    """Generates exact WPM-based timing tracks and optional valid silent WAV audio.

    Used automatically when `narration_mode == "text"` (written-only silent tutorial mode)
    or when `tts.provider == "silent"` (offline/test runs).
    """

    def __init__(
        self,
        duration_config: DurationConfig,
        sample_rate: int = 48_000,
        min_empty_duration_sec: float = 1.0,
    ) -> None:
        self.duration_config = duration_config
        self.sample_rate = sample_rate
        self.min_empty_duration_sec = max(0.1, float(min_empty_duration_sec))

    def synthesize(
        self,
        scene_id: str,
        text: str,
        output_path: Optional[Path],
        language: Language,
        narration_mode: NarrationMode,
    ) -> AudioArtifact:
        """Compute reading/speaking duration, build proportional captions, and optionally emit silent WAV."""
        words = text.split()
        wpm = self.duration_config.effective_wpm(language, narration_mode)

        if words:
            duration_sec = round((len(words) / wpm) * 60.0, 3)
            duration_sec = max(0.05, duration_sec)
        else:
            duration_sec = round(self.min_empty_duration_sec, 3)

        word_timings, caption_segments = build_proportional_timings(
            text=text,
            duration_sec=duration_sec,
        )

        audio_path_str: Optional[str] = None
        if output_path is not None:
            written = write_silent_wav(
                output_path=Path(output_path),
                duration_sec=duration_sec,
                sample_rate=self.sample_rate,
            )
            audio_path_str = str(written)

        return AudioArtifact(
            scene_id=scene_id,
            audio_path=audio_path_str,
            duration_sec=duration_sec,
            has_voice=False,
            word_timings=word_timings,
            caption_segments=caption_segments,
        )
