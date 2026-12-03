"""EdgeTTSProvider using Microsoft Edge neural voices with WordBoundary timing capture."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Coroutine, Optional, TypeVar

from paper2tutorial.config import DurationConfig, TTSConfig
from paper2tutorial.exceptions import TTSError
from paper2tutorial.models import AudioArtifact, Language, NarrationMode, WordTiming
from paper2tutorial.tts.base import (
    BaseTTSProvider,
    build_proportional_timings,
    group_word_timings_into_captions,
    probe_audio_duration,
)

T = TypeVar("T")


def _run_async(coro: Coroutine[object, object, T]) -> T:
    """Safely run an async coroutine from sync code even if an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


class EdgeTTSProvider(BaseTTSProvider):
    """Synthesizes neural voiceovers via `edge-tts` and extracts accurate word boundaries."""

    def __init__(self, tts_config: TTSConfig, duration_config: DurationConfig) -> None:
        self.tts_config = tts_config
        self.duration_config = duration_config

    def synthesize(
        self,
        scene_id: str,
        text: str,
        output_path: Optional[Path],
        language: Language,
        narration_mode: NarrationMode,
    ) -> AudioArtifact:
        """Generate speech audio and word/caption timings using Edge TTS."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise TTSError(f"Cannot synthesize empty narration for scene '{scene_id}'.")
        if output_path is None:
            raise TTSError(f"EdgeTTSProvider requires a valid output_path for scene '{scene_id}'.")

        try:
            import edge_tts  # type: ignore[import-untyped]
        except ImportError as exc:
            raise TTSError(
                "edge-tts package is not installed. Install it with `pip install edge-tts`."
            ) from exc

        voice = self.tts_config.voice_for_language(language)
        rate = self.tts_config.rate
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        async def _stream_audio() -> tuple[bytes, list[WordTiming]]:
            communicate = edge_tts.Communicate(text=cleaned_text, voice=voice, rate=rate)
            word_timings: list[WordTiming] = []
            audio_buffer = bytearray()

            async for chunk in communicate.stream():
                chunk_type = chunk.get("type")
                if chunk_type == "audio":
                    data = chunk.get("data", b"")
                    if data:
                        audio_buffer.extend(data)
                elif chunk_type == "WordBoundary":
                    word_text = str(chunk.get("text", "")).strip()
                    # edge-tts emits offset and duration in 100-nanosecond ticks.
                    offset_sec = float(chunk.get("offset", 0)) / 10_000_000.0
                    dur_sec = float(chunk.get("duration", 0)) / 10_000_000.0
                    if word_text:
                        start = max(0.0, round(offset_sec, 3))
                        end = max(start, round(offset_sec + dur_sec, 3))
                        word_timings.append(
                            WordTiming(text=word_text, start_sec=start, end_sec=end)
                        )
            return bytes(audio_buffer), word_timings

        try:
            audio_bytes, word_timings = _run_async(_stream_audio())
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(
                f"Edge TTS synthesis failed for scene '{scene_id}' (voice={voice}): {exc}"
            ) from exc

        if not audio_bytes:
            raise TTSError(
                f"Edge TTS returned zero audio bytes for scene '{scene_id}' (voice={voice})."
            )
        target_path.write_bytes(audio_bytes)

        # Measure actual audio duration: ffprobe -> WordBoundary max -> WPM fallback.
        measured = probe_audio_duration(target_path)
        if measured is not None and measured > 0:
            duration_sec = measured
        elif word_timings and word_timings[-1].end_sec > 0:
            duration_sec = round(word_timings[-1].end_sec, 3)
        else:
            wpm = self.duration_config.effective_wpm(language, narration_mode)
            duration_sec = max(0.5, round((len(cleaned_text.split()) / wpm) * 60.0, 3))

        if word_timings:
            caption_segments = group_word_timings_into_captions(word_timings)
        else:
            word_timings, caption_segments = build_proportional_timings(
                text=cleaned_text,
                duration_sec=duration_sec,
            )

        return AudioArtifact(
            scene_id=scene_id,
            audio_path=str(target_path),
            duration_sec=duration_sec,
            has_voice=True,
            word_timings=word_timings,
            caption_segments=caption_segments,
        )
