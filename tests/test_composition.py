"""Unit and integration tests for FFmpeg composition and ffprobe verification."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from paper2tutorial.composition import (
    MediaInfo,
    VideoComposer,
    check_system_tools,
    probe_media,
)
from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import CompositionError
from paper2tutorial.models import AudioArtifact, RenderedScene

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_colorbars_mp4(path: Path, duration_sec: float = 1.5, size: str = "320x180", fps: int = 30) -> Path:
    """Create a tiny synthetic H.264 MP4 video clip using FFmpeg testsrc."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec:.3f}:size={size}:rate={fps}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def _make_sine_wav(path: Path, duration_sec: float = 1.5, freq: int = 440) -> Path:
    """Create a synthetic sine-wave WAV file using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:sample_rate=44100:duration={duration_sec:.3f}",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def test_check_system_tools_keys() -> None:
    tools = check_system_tools()
    expected = {"ffmpeg", "ffprobe", "manim", "pdflatex", "dvisvgm"}
    assert set(tools.keys()) == expected
    for val in tools.values():
        assert val is None or isinstance(val, str)


def test_probe_media_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CompositionError, match="does not exist"):
        probe_media(tmp_path / "nonexistent.mp4")


def test_example_yaml_parses_cleanly() -> None:
    example_yaml = REPO_ROOT / "paper2tutorial.example.yaml"
    assert example_yaml.exists()
    cfg = PipelineConfig.from_yaml(example_yaml)
    assert cfg.duration.min_sec >= 180.0
    assert cfg.duration.max_sec <= 600.0
    assert cfg.narration_mode in ("voice", "text", "voice_and_text")


def test_compose_empty_scenes_raises(tmp_path: Path) -> None:
    cfg = PipelineConfig(work_dir=str(tmp_path / "work"), output_dir=str(tmp_path / "out"))
    composer = VideoComposer(cfg)
    with pytest.raises(CompositionError, match="empty"):
        composer.compose([], [], None, tmp_path / "out" / "final.mp4", tmp_path / "work")


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_probe_media_synthetic_video(tmp_path: Path) -> None:
    video_path = _make_colorbars_mp4(tmp_path / "bars.mp4", duration_sec=1.5, size="640x360", fps=24)
    info = probe_media(video_path)
    assert isinstance(info, MediaInfo)
    assert info.has_video is True
    assert info.has_audio is False
    assert info.width == 640
    assert info.height == 360
    assert abs(info.fps - 24.0) < 0.5
    assert abs(info.duration_sec - 1.5) < 0.15
    assert info.video_codec == "h264"


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_mux_scene_voice_and_tpad(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.animation.quality = "low"
    cfg.animation.fps = 24
    composer = VideoComposer(cfg)

    # Video (1.0s) is shorter than audio (2.0s) -> should pad cleanly with tpad.
    src_video = _make_colorbars_mp4(tmp_path / "short.mp4", duration_sec=1.0, size="320x180", fps=24)
    src_audio = _make_sine_wav(tmp_path / "voice.wav", duration_sec=2.0)
    artifact = AudioArtifact(
        scene_id="scene_01",
        audio_path=str(src_audio),
        duration_sec=2.0,
        has_voice=True,
    )

    out_clip = composer.mux_scene(src_video, artifact, tmp_path / "muxed_voice.mp4")
    info = probe_media(out_clip)
    assert info.has_video is True
    assert info.has_audio is True
    assert info.video_codec == "h264"
    assert info.audio_codec == "aac"
    assert (info.width, info.height) == cfg.animation.resolution()
    assert abs(info.duration_sec - 2.0) < 0.25


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_mux_scene_silent_mode_and_trim(tmp_path: Path) -> None:
    cfg = PipelineConfig(narration_mode="text")
    cfg.animation.quality = "low"
    cfg.animation.fps = 24
    composer = VideoComposer(cfg)

    # Video (2.8s) is longer than target silent duration (1.5s) -> should trim & add silent AAC.
    src_video = _make_colorbars_mp4(tmp_path / "long.mp4", duration_sec=2.8, size="320x180", fps=24)
    artifact = AudioArtifact(
        scene_id="scene_02",
        audio_path=None,
        duration_sec=1.5,
        has_voice=False,
    )

    out_clip = composer.mux_scene(src_video, artifact, tmp_path / "muxed_silent.mp4")
    info = probe_media(out_clip)
    assert info.has_video is True
    assert info.has_audio is True
    assert info.audio_codec == "aac"
    assert abs(info.duration_sec - 1.5) < 0.2


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_compose_concat_bgm_and_subtitles(tmp_path: Path) -> None:
    v1 = _make_colorbars_mp4(tmp_path / "s1.mp4", duration_sec=1.5, size="320x180", fps=24)
    v2 = _make_colorbars_mp4(tmp_path / "s2.mp4", duration_sec=1.5, size="320x180", fps=24)
    a1_wav = _make_sine_wav(tmp_path / "a1.wav", duration_sec=1.5, freq=440)
    bgm_wav = _make_sine_wav(tmp_path / "bgm.wav", duration_sec=1.0, freq=220)

    srt_path = tmp_path / "subtitles.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,400\nScaled Dot-Product Attention\n\n"
        "2\n00:00:01,500 --> 00:00:02,900\nMulti-Head Transformer Pipeline\n",
        encoding="utf-8",
    )

    rendered = [
        RenderedScene(scene_id="scene_01", video_path=str(v1), duration_sec=1.5),
        RenderedScene(scene_id="scene_02", video_path=str(v2), duration_sec=1.5),
    ]
    artifacts = [
        AudioArtifact(scene_id="scene_01", audio_path=str(a1_wav), duration_sec=1.5, has_voice=True),
        AudioArtifact(scene_id="scene_02", audio_path=None, duration_sec=1.5, has_voice=False),
    ]

    # 1. Fast concat-only composition
    cfg_basic = PipelineConfig()
    cfg_basic.animation.quality = "low"
    cfg_basic.animation.fps = 24
    composer_basic = VideoComposer(cfg_basic)
    out_basic, info_basic = composer_basic.compose(
        rendered,
        artifacts,
        srt_path,
        tmp_path / "out_basic.mp4",
        tmp_path / "work_basic",
    )
    assert out_basic.exists()
    assert (tmp_path / "work_basic" / "clips" / "clip_00.mp4").exists()
    assert (tmp_path / "work_basic" / "clips" / "clip_01.mp4").exists()
    assert info_basic.has_video and info_basic.has_audio
    assert abs(info_basic.duration_sec - 3.0) < 0.35

    # 2. Composition with BGM ducking + burned SRT subtitles
    cfg_post = PipelineConfig()
    cfg_post.animation.quality = "low"
    cfg_post.animation.fps = 24
    cfg_post.composition.bgm_path = str(bgm_wav)
    cfg_post.composition.bgm_volume_db = -26.0
    cfg_post.composition.burn_subtitles = True
    composer_post = VideoComposer(cfg_post)
    out_post, info_post = composer_post.compose(
        rendered,
        artifacts,
        srt_path,
        tmp_path / "out_post.mp4",
        tmp_path / "work_post",
    )
    assert out_post.exists()
    assert info_post.has_video and info_post.has_audio
    assert abs(info_post.duration_sec - 3.0) < 0.35
