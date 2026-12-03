"""Unit tests for SilentTextTimingProvider, TTS factory, storyboard synthesis, and SRT subtitles."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import pytest

from paper2tutorial.config import DurationConfig, PipelineConfig, TTSConfig
from paper2tutorial.exceptions import TTSError
from paper2tutorial.models import AudioArtifact, SceneSpec, Storyboard, WordTiming
from paper2tutorial.tts import (
    EdgeTTSProvider,
    ElevenLabsTTSProvider,
    GeminiTTSProvider,
    OpenAITTSProvider,
    SilentTextTimingProvider,
    create_tts_provider,
    generate_srt,
    synthesize_storyboard_audio,
)
from paper2tutorial.tts.subtitles import format_srt_timestamp


class TestSilentTextTimingProvider:
    def test_creates_valid_silent_wav_and_exact_reading_timing(self, tmp_path: Path) -> None:
        duration_cfg = DurationConfig(reading_wpm_en=165.0, speaking_wpm_en=150.0)
        provider = SilentTextTimingProvider(duration_cfg)

        text = (
            "Transformers replace recurrent layers with parallel self-attention blocks. "
            "Each token computes query, key, and value projections simultaneously to capture "
            "long-range dependencies across the entire sequence in constant path length."
        )
        words = text.split()
        expected_sec = round((len(words) / 165.0) * 60.0, 3)

        wav_path = tmp_path / "audio" / "scene_01.wav"
        artifact = provider.synthesize(
            scene_id="scene_01",
            text=text,
            output_path=wav_path,
            language="en",
            narration_mode="text",
        )

        assert artifact.scene_id == "scene_01"
        assert artifact.has_voice is False
        assert artifact.audio_path == str(wav_path)
        assert math.isclose(artifact.duration_sec, expected_sec, abs_tol=1e-3)
        assert wav_path.exists()

        # Verify valid 48kHz mono 16-bit PCM WAV header and duration.
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 48_000
            wav_dur = wf.getnframes() / float(wf.getframerate())
            assert math.isclose(wav_dur, expected_sec, abs_tol=0.02)

        # Verify monotonic word_timings and caption_segments spanning [0, duration_sec].
        assert len(artifact.word_timings) == len(words)
        assert artifact.word_timings[0].start_sec == 0.0
        assert math.isclose(artifact.word_timings[-1].end_sec, artifact.duration_sec, abs_tol=1e-3)
        assert len(artifact.caption_segments) >= 2
        assert artifact.caption_segments[0].start_sec == 0.0
        assert math.isclose(
            artifact.caption_segments[-1].end_sec,
            artifact.duration_sec,
            abs_tol=1e-3,
        )
        for prev, curr in zip(artifact.caption_segments, artifact.caption_segments[1:]):
            assert prev.end_sec <= curr.start_sec + 1e-3

    def test_pure_silent_mode_without_output_path_and_empty_text(self) -> None:
        provider = SilentTextTimingProvider(DurationConfig())
        artifact = provider.synthesize(
            scene_id="scene_empty",
            text="   ",
            output_path=None,
            language="tr",
            narration_mode="text",
        )
        assert artifact.audio_path is None
        assert artifact.has_voice is False
        assert artifact.duration_sec > 0
        assert artifact.caption_segments == []

    def test_distinguishes_turkish_speaking_vs_reading_speed(self) -> None:
        cfg = DurationConfig(speaking_wpm_tr=130.0, reading_wpm_tr=145.0)
        provider = SilentTextTimingProvider(cfg)
        text = " ".join(f"kelime{i}" for i in range(65))

        voice_art = provider.synthesize("s1", text, None, language="tr", narration_mode="voice")
        text_art = provider.synthesize("s2", text, None, language="tr", narration_mode="text")

        assert math.isclose(voice_art.duration_sec, 30.0, abs_tol=1e-3)
        assert text_art.duration_sec < voice_art.duration_sec


class TestTTSFactoryAndSynthesis:
    def test_create_tts_provider_uses_silent_in_text_mode(self) -> None:
        cfg = PipelineConfig(
            narration_mode="text",
            tts=TTSConfig(provider="edge"),
        )
        provider = create_tts_provider(cfg)
        assert isinstance(provider, SilentTextTimingProvider)

    def test_create_tts_provider_respects_configured_voice_providers(self) -> None:
        assert isinstance(
            create_tts_provider(PipelineConfig(narration_mode="voice", tts=TTSConfig(provider="silent"))),
            SilentTextTimingProvider,
        )
        assert isinstance(
            create_tts_provider(PipelineConfig(narration_mode="voice", tts=TTSConfig(provider="edge"))),
            EdgeTTSProvider,
        )
        assert isinstance(
            create_tts_provider(PipelineConfig(narration_mode="voice_and_text", tts=TTSConfig(provider="gemini"))),
            GeminiTTSProvider,
        )
        assert isinstance(
            create_tts_provider(PipelineConfig(narration_mode="voice", tts=TTSConfig(provider="openai"))),
            OpenAITTSProvider,
        )
        assert isinstance(
            create_tts_provider(PipelineConfig(narration_mode="voice", tts=TTSConfig(provider="elevenlabs"))),
            ElevenLabsTTSProvider,
        )

    def test_api_providers_raise_clear_tts_error_when_key_missing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ELEVENLABS_API_KEY"):
            monkeypatch.delenv(env_name, raising=False)

        dur_cfg = DurationConfig()
        for cls in (GeminiTTSProvider, OpenAITTSProvider, ElevenLabsTTSProvider):
            provider = cls(TTSConfig(), dur_cfg)
            with pytest.raises(TTSError, match="API key"):
                provider.synthesize("s1", "Hello world.", tmp_path / "out.mp3", "en", "voice")

    def test_synthesize_storyboard_audio_updates_scene_durations(self, tmp_path: Path) -> None:
        cfg = PipelineConfig(
            language="en",
            narration_mode="text",
            duration=DurationConfig(scene_padding_sec=0.8),
        )
        storyboard = Storyboard(
            paper_title="Test Paper",
            language="en",
            narration_mode="text",
            scenes=[
                SceneSpec(
                    scene_id="scene_01",
                    index=0,
                    title="Intro",
                    visual_type="title_card",
                    narration_text="Attention mechanisms allow parallel sequence processing across all tokens.",
                    target_duration_sec=10.0,
                ),
                SceneSpec(
                    scene_id="scene_02",
                    index=1,
                    title="Math",
                    visual_type="math_derivation",
                    narration_text="Dot products between queries and keys are scaled by square root of dimension.",
                    target_duration_sec=12.0,
                ),
            ],
        )

        artifacts = synthesize_storyboard_audio(storyboard, cfg, tmp_path / "audio")

        assert len(artifacts) == 2
        for scene, artifact in zip(storyboard.scenes, artifacts):
            assert artifact.audio_path is not None
            assert Path(artifact.audio_path).exists()
            assert scene.actual_audio_duration_sec == artifact.duration_sec
            assert scene.effective_duration_sec == round(artifact.duration_sec + 0.8, 3)
            assert len(scene.on_screen_captions) >= 1


class TestSRTSubtitles:
    def test_format_srt_timestamp_handles_boundaries(self) -> None:
        assert format_srt_timestamp(0.0) == "00:00:00,000"
        assert format_srt_timestamp(-2.5) == "00:00:00,000"
        assert format_srt_timestamp(59.9999) == "00:01:00,000"
        assert format_srt_timestamp(3661.234) == "01:01:01,234"

    def test_generate_srt_accumulates_seamlessly_across_scenes(self, tmp_path: Path) -> None:
        artifacts = [
            AudioArtifact(
                scene_id="scene_01",
                duration_sec=10.0,
                has_voice=False,
                caption_segments=[
                    WordTiming(text="First scene opening.", start_sec=0.0, end_sec=4.5),
                    WordTiming(text="First scene closing.", start_sec=4.5, end_sec=10.0),
                ],
            ),
            AudioArtifact(
                scene_id="scene_02",
                duration_sec=8.25,
                has_voice=False,
                caption_segments=[
                    WordTiming(text="Second scene starts cleanly.", start_sec=0.0, end_sec=8.25),
                ],
            ),
        ]

        srt_file = tmp_path / "subtitles" / "tutorial.srt"
        srt_text = generate_srt(artifacts, scene_padding_sec=0.8, output_path=srt_file)

        assert srt_file.exists()
        assert srt_file.read_text(encoding="utf-8") == srt_text

        blocks = [b for b in srt_text.strip().split("\n\n") if b]
        assert len(blocks) == 3

        assert blocks[0] == "1\n00:00:00,000 --> 00:00:04,500\nFirst scene opening."
        assert blocks[1] == "2\n00:00:04,500 --> 00:00:10,000\nFirst scene closing."
        # Scene 2 starts at 10.0 + 0.8 = 10.8s and ends at 10.8 + 8.25 = 19.05s.
        assert blocks[2] == "3\n00:00:10,800 --> 00:00:19,050\nSecond scene starts cleanly."
