"""Media probing and system tool verification utilities using ffprobe and shutil."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from paper2tutorial.exceptions import CompositionError

REQUIRED_AND_OPTIONAL_TOOLS: tuple[str, ...] = (
    "ffmpeg",
    "ffprobe",
    "manim",
    "pdflatex",
    "dvisvgm",
)


class MediaInfo(BaseModel):
    """Structured metadata extracted from a media file via ffprobe."""

    duration_sec: float = Field(ge=0.0)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    fps: float = Field(default=0.0, ge=0.0)
    has_video: bool = False
    has_audio: bool = False
    video_codec: str = ""
    audio_codec: str = ""


def _parse_frame_rate(raw_rate: Optional[str]) -> float:
    """Parse an ffprobe rational frame-rate string such as '30/1' or '30000/1001'."""
    if not raw_rate:
        return 0.0
    text = raw_rate.strip()
    if "/" in text:
        num_str, den_str = text.split("/", 1)
        try:
            num = float(num_str)
            den = float(den_str)
            if den <= 0.0 or num <= 0.0:
                return 0.0
            return round(num / den, 4)
        except ValueError:
            return 0.0
    try:
        val = float(text)
        return round(val, 4) if val > 0.0 else 0.0
    except ValueError:
        return 0.0


def _parse_float(value: object) -> Optional[float]:
    """Safely parse a positive float from ffprobe metadata."""
    if value is None:
        return None
    try:
        parsed = float(value)
        return parsed if parsed > 0.0 else None
    except (TypeError, ValueError):
        return None


def probe_media(path: str | Path) -> MediaInfo:
    """Probe a video or audio file with ffprobe and return structured MediaInfo.

    Args:
        path: Path to the media file to inspect.

    Returns:
        MediaInfo populated with duration, resolution, frame rate, and codec info.

    Raises:
        CompositionError: If the file is missing, ffprobe is unavailable, or probing fails.
    """
    media_path = Path(path)
    if not media_path.exists():
        raise CompositionError(f"Media file does not exist: {media_path}")
    if not media_path.is_file():
        raise CompositionError(f"Media path is not a file: {media_path}")

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise CompositionError(
            "ffprobe executable not found on PATH. Please install FFmpeg."
        )

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompositionError(f"Failed to invoke ffprobe on {media_path}: {exc}") from exc

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise CompositionError(
            f"ffprobe failed (exit {proc.returncode}) for {media_path}: {stderr or 'unknown error'}"
        )

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise CompositionError(
            f"ffprobe returned invalid JSON for {media_path}: {exc}"
        ) from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    has_video = False
    has_audio = False
    width = 0
    height = 0
    fps = 0.0
    video_codec = ""
    audio_codec = ""
    stream_durations: list[float] = []

    for stream in streams:
        codec_type = stream.get("codec_type")
        dur = _parse_float(stream.get("duration"))
        if dur is not None:
            stream_durations.append(dur)

        if codec_type == "video" and not has_video:
            has_video = True
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            video_codec = str(stream.get("codec_name") or "")
            fps = _parse_frame_rate(stream.get("avg_frame_rate"))
            if fps <= 0.0:
                fps = _parse_frame_rate(stream.get("r_frame_rate"))
        elif codec_type == "audio" and not has_audio:
            has_audio = True
            audio_codec = str(stream.get("codec_name") or "")

    duration_sec = _parse_float(fmt.get("duration"))
    if duration_sec is None and stream_durations:
        duration_sec = max(stream_durations)

    if duration_sec is None:
        raise CompositionError(
            f"Could not determine media duration via ffprobe for {media_path}."
        )

    return MediaInfo(
        duration_sec=round(duration_sec, 4),
        width=width,
        height=height,
        fps=fps,
        has_video=has_video,
        has_audio=has_audio,
        video_codec=video_codec,
        audio_codec=audio_codec,
    )


def check_system_tools() -> dict[str, Optional[str]]:
    """Check availability of required and optional external CLI tools on PATH.

    Returns:
        Mapping of tool name ('ffmpeg', 'ffprobe', 'manim', 'pdflatex', 'dvisvgm')
        to its resolved absolute executable path, or None if not found.
    """
    return {tool: shutil.which(tool) for tool in REQUIRED_AND_OPTIONAL_TOOLS}
