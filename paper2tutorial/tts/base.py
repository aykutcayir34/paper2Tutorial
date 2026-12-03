"""Abstract TTS provider interface and shared timing/audio helper utilities."""

from __future__ import annotations

import shutil
import subprocess
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from paper2tutorial.models import AudioArtifact, Language, NarrationMode, WordTiming
from paper2tutorial.planning.storyboard import split_into_captions


class BaseTTSProvider(ABC):
    """Abstract base class for speech synthesis and silent reading-timing providers."""

    @abstractmethod
    def synthesize(
        self,
        scene_id: str,
        text: str,
        output_path: Optional[Path],
        language: Language,
        narration_mode: NarrationMode,
    ) -> AudioArtifact:
        """Synthesize audio (or silent timing track) and return timing metadata."""


def write_silent_wav(
    output_path: Path,
    duration_sec: float,
    sample_rate: int = 48_000,
) -> Path:
    """Write a valid 48kHz mono 16-bit PCM silent WAV file using Python stdlib `wave`."""
    safe_duration = max(0.05, float(duration_sec))
    total_frames = max(1, int(round(safe_duration * sample_rate)))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write in 1-second chunks (96 KB each for 48kHz mono 16-bit PCM) to keep memory tiny.
    chunk_frames = sample_rate
    zero_chunk = b"\x00\x00" * chunk_frames

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        remaining = total_frames
        while remaining > 0:
            to_write = min(remaining, chunk_frames)
            if to_write == chunk_frames:
                wf.writeframes(zero_chunk)
            else:
                wf.writeframes(b"\x00\x00" * to_write)
            remaining -= to_write

    return output_path


def probe_audio_duration(audio_path: Path) -> Optional[float]:
    """Measure exact audio duration in seconds via `ffprobe` (or stdlib `wave` for WAV)."""
    path = Path(audio_path)
    if not path.exists() or path.stat().st_size == 0:
        return None

    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0 and frames > 0:
                    return round(frames / float(rate), 3)
        except Exception:
            pass

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            raw_val = proc.stdout.strip()
            if raw_val:
                val = float(raw_val)
                if val > 0:
                    return round(val, 3)
        except Exception:
            return None

    return None


def _word_weight(word: str) -> float:
    """Compute a proportional duration weight for a word based on length and punctuation."""
    stripped = word.strip()
    base = max(2.0, float(len(stripped)))
    if stripped and stripped[-1] in ".!?":
        base += 2.5
    elif stripped and stripped[-1] in ",;:—–":
        base += 1.2
    return base


def build_proportional_timings(
    text: str,
    duration_sec: float,
    max_words_per_caption: int = 14,
) -> tuple[list[WordTiming], list[WordTiming]]:
    """Build proportional word_timings and caption_segments spanning [0.0, duration_sec]."""
    safe_duration = max(0.05, float(duration_sec))
    captions = split_into_captions(text, max_words_per_caption=max_words_per_caption)
    if not captions:
        return [], []

    caption_word_lists = [cap.split() for cap in captions]
    flat_words = [word for wlist in caption_word_lists for word in wlist]
    if not flat_words:
        return [], []

    weights = [_word_weight(w) for w in flat_words]
    total_weight = sum(weights)

    word_timings: list[WordTiming] = []
    cursor = 0.0
    for idx, (word, weight) in enumerate(zip(flat_words, weights)):
        start_sec = round(cursor, 3)
        if idx == len(flat_words) - 1:
            end_sec = round(safe_duration, 3)
        else:
            cursor += (weight / total_weight) * safe_duration
            end_sec = round(min(safe_duration, cursor), 3)
        if end_sec < start_sec:
            end_sec = start_sec
        word_timings.append(WordTiming(text=word, start_sec=start_sec, end_sec=end_sec))

    caption_segments: list[WordTiming] = []
    offset = 0
    for cap_text, wlist in zip(captions, caption_word_lists):
        count = len(wlist)
        if count == 0:
            continue
        seg_words = word_timings[offset : offset + count]
        offset += count
        caption_segments.append(
            WordTiming(
                text=cap_text,
                start_sec=seg_words[0].start_sec,
                end_sec=seg_words[-1].end_sec,
            )
        )

    return word_timings, caption_segments


def group_word_timings_into_captions(
    word_timings: list[WordTiming],
    max_words_per_caption: int = 14,
) -> list[WordTiming]:
    """Group a sequence of word-level timings into readable sentence/clause caption segments."""
    if not word_timings:
        return []

    max_words = max(4, max_words_per_caption)
    segments: list[WordTiming] = []
    bucket: list[WordTiming] = []

    def _flush() -> None:
        if not bucket:
            return
        text = " ".join(w.text.strip() for w in bucket if w.text.strip())
        if text:
            start = bucket[0].start_sec
            end = max(start, bucket[-1].end_sec)
            segments.append(WordTiming(text=text, start_sec=round(start, 3), end_sec=round(end, 3)))
        bucket.clear()

    for wt in word_timings:
        bucket.append(wt)
        token = wt.text.strip()
        ends_sentence = bool(token) and token[-1] in ".!?;"
        ends_clause = bool(token) and token[-1] in ",:—–"
        if ends_sentence or len(bucket) >= max_words or (ends_clause and len(bucket) >= max_words - 4):
            _flush()

    _flush()
    return segments
