"""SRT subtitle generation accumulating caption timings seamlessly across scenes."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from paper2tutorial.models import AudioArtifact
from paper2tutorial.tts.base import group_word_timings_into_captions


def format_srt_timestamp(seconds: float) -> str:
    """Format a non-negative time in seconds as `HH:MM:SS,mmm`."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def generate_srt(
    artifacts: list[AudioArtifact],
    scene_padding_sec: float = 0.0,
    output_path: Optional[Path] = None,
) -> str:
    """Generate a complete multi-scene SRT subtitle file accumulated across all artifacts.

    Args:
        artifacts: Ordered list of per-scene AudioArtifact objects.
        scene_padding_sec: Inter-scene padding added after each scene's audio duration.
        output_path: Optional file path where the SRT content will be written as UTF-8.

    Returns:
        Formatted SRT subtitle string.
    """
    padding = max(0.0, float(scene_padding_sec))
    blocks: list[str] = []
    cue_index = 1
    offset_sec = 0.0

    for artifact in artifacts:
        segments = artifact.caption_segments
        if not segments and artifact.word_timings:
            segments = group_word_timings_into_captions(artifact.word_timings)

        scene_end_limit = offset_sec + artifact.duration_sec

        for seg in segments:
            cue_text = seg.text.strip()
            if not cue_text:
                continue

            start = offset_sec + max(0.0, seg.start_sec)
            end = offset_sec + max(seg.start_sec, seg.end_sec)
            if end > scene_end_limit:
                end = max(start, scene_end_limit)
            if end <= start:
                end = start + 0.05

            start_ts = format_srt_timestamp(start)
            end_ts = format_srt_timestamp(end)
            blocks.append(f"{cue_index}\n{start_ts} --> {end_ts}\n{cue_text}")
            cue_index += 1

        offset_sec += artifact.duration_sec + padding

    srt_content = "\n\n".join(blocks) + ("\n" if blocks else "")

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(srt_content, encoding="utf-8")

    return srt_content
