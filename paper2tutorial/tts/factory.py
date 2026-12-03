"""TTS provider factory and storyboard-level audio/timing synthesis orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import TTSError
from paper2tutorial.models import AudioArtifact, Storyboard
from paper2tutorial.tts.api_providers import (
    ElevenLabsTTSProvider,
    GeminiTTSProvider,
    OpenAITTSProvider,
)
from paper2tutorial.tts.base import BaseTTSProvider
from paper2tutorial.tts.edge_provider import EdgeTTSProvider
from paper2tutorial.tts.mock_provider import SilentTextTimingProvider


def create_tts_provider(config: PipelineConfig) -> BaseTTSProvider:
    """Instantiate the appropriate TTS/timing provider for the pipeline configuration.

    Automatically selects `SilentTextTimingProvider` whenever `config.narration_mode == "text"`
    (written-only silent video mode) or `config.tts.provider == "silent"`.
    """
    if config.narration_mode == "text" or config.tts.provider == "silent":
        return SilentTextTimingProvider(duration_config=config.duration)

    provider_name = config.tts.provider
    if provider_name == "edge":
        return EdgeTTSProvider(tts_config=config.tts, duration_config=config.duration)
    if provider_name == "gemini":
        return GeminiTTSProvider(tts_config=config.tts, duration_config=config.duration)
    if provider_name == "openai":
        return OpenAITTSProvider(tts_config=config.tts, duration_config=config.duration)
    if provider_name == "elevenlabs":
        return ElevenLabsTTSProvider(tts_config=config.tts, duration_config=config.duration)

    raise TTSError(f"Unsupported TTS provider: '{provider_name}'.")


def _audio_extension_for(provider: BaseTTSProvider, config: PipelineConfig) -> str:
    if isinstance(provider, (SilentTextTimingProvider, GeminiTTSProvider)):
        return ".wav"
    if config.narration_mode == "text" or config.tts.provider in ("silent", "gemini"):
        return ".wav"
    return ".mp3"


def synthesize_storyboard_audio(
    storyboard: Storyboard,
    config: PipelineConfig,
    audio_dir: Path,
    provider: Optional[BaseTTSProvider] = None,
) -> list[AudioArtifact]:
    """Synthesize audio/timing artifacts for every scene in a Storyboard.

    Updates `scene.actual_audio_duration_sec` and
    `scene.effective_duration_sec = audio.duration_sec + config.duration.scene_padding_sec`
    in place on the storyboard scenes.
    """
    tts_provider = provider or create_tts_provider(config)
    output_dir = Path(audio_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ext = _audio_extension_for(tts_provider, config)
    padding = config.duration.scene_padding_sec
    artifacts: list[AudioArtifact] = []

    for scene in storyboard.scenes:
        output_path = output_dir / f"{scene.scene_id}{ext}"
        artifact = tts_provider.synthesize(
            scene_id=scene.scene_id,
            text=scene.narration_text,
            output_path=output_path,
            language=storyboard.language,
            narration_mode=storyboard.narration_mode,
        )
        scene.actual_audio_duration_sec = round(artifact.duration_sec, 3)
        scene.effective_duration_sec = round(artifact.duration_sec + padding, 3)
        if not scene.on_screen_captions and artifact.caption_segments:
            scene.on_screen_captions = [seg.text for seg in artifact.caption_segments]
        artifacts.append(artifact)

    return artifacts
