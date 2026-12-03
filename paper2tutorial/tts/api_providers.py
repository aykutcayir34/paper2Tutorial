"""Optional cloud API TTS providers: Gemini, OpenAI, and ElevenLabs."""

from __future__ import annotations

import base64
import os
import wave
from pathlib import Path
from typing import Optional

from paper2tutorial.config import DurationConfig, TTSConfig
from paper2tutorial.exceptions import TTSError
from paper2tutorial.models import AudioArtifact, Language, NarrationMode
from paper2tutorial.tts.base import (
    BaseTTSProvider,
    build_proportional_timings,
    probe_audio_duration,
)

_OPENAI_VALID_VOICES = {
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "onyx",
    "nova",
    "sage",
    "shimmer",
    "verse",
}


def _resolve_api_key(
    configured_env: Optional[str],
    default_envs: tuple[str, ...],
    provider_label: str,
) -> str:
    env_candidates = (configured_env,) if configured_env else default_envs
    for env_name in env_candidates:
        if env_name:
            val = os.getenv(env_name, "").strip()
            if val:
                return val
    expected = ", ".join(name for name in env_candidates if name)
    raise TTSError(
        f"{provider_label} API key not found. Set one of the environment variables: {expected}."
    )


def _finalize_api_artifact(
    scene_id: str,
    text: str,
    output_path: Path,
    language: Language,
    narration_mode: NarrationMode,
    duration_config: DurationConfig,
) -> AudioArtifact:
    measured = probe_audio_duration(output_path)
    if measured is not None and measured > 0:
        duration_sec = measured
    else:
        wpm = duration_config.effective_wpm(language, narration_mode)
        duration_sec = max(0.5, round((len(text.split()) / wpm) * 60.0, 3))

    word_timings, caption_segments = build_proportional_timings(
        text=text,
        duration_sec=duration_sec,
    )
    return AudioArtifact(
        scene_id=scene_id,
        audio_path=str(output_path),
        duration_sec=duration_sec,
        has_voice=True,
        word_timings=word_timings,
        caption_segments=caption_segments,
    )


def _write_pcm_as_wav(pcm_bytes: bytes, output_path: Path, sample_rate: int = 24_000) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


class GeminiTTSProvider(BaseTTSProvider):
    """Synthesizes speech using Google Gemini TTS via `google-genai` SDK."""

    def __init__(
        self,
        tts_config: TTSConfig,
        duration_config: DurationConfig,
        model: str = "gemini-2.5-flash-preview-tts",
        voice_name: str = "Kore",
    ) -> None:
        self.tts_config = tts_config
        self.duration_config = duration_config
        self.model = model
        self.voice_name = voice_name

    def synthesize(
        self,
        scene_id: str,
        text: str,
        output_path: Optional[Path],
        language: Language,
        narration_mode: NarrationMode,
    ) -> AudioArtifact:
        cleaned = text.strip()
        if not cleaned:
            raise TTSError(f"Cannot synthesize empty narration for scene '{scene_id}'.")
        if output_path is None:
            raise TTSError(f"GeminiTTSProvider requires output_path for scene '{scene_id}'.")

        api_key = _resolve_api_key(
            self.tts_config.api_key_env,
            ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            "Gemini TTS",
        )

        try:
            from google import genai  # type: ignore[import-untyped]
            from google.genai import types  # type: ignore[import-untyped]
        except ImportError as exc:
            raise TTSError(
                "google-genai SDK is not installed. Install it with `pip install google-genai`."
            ) from exc

        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        configured_voice = self.tts_config.voice_for_language(language)
        selected_voice = (
            self.voice_name
            if "Neural" in configured_voice or not configured_voice
            else configured_voice
        )

        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=cleaned,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=selected_voice
                            )
                        )
                    ),
                ),
            )
            audio_bytes: Optional[bytes] = None
            mime_type = ""
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                for part in getattr(content, "parts", None) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        raw_data = inline.data
                        audio_bytes = (
                            base64.b64decode(raw_data)
                            if isinstance(raw_data, str)
                            else bytes(raw_data)
                        )
                        mime_type = str(getattr(inline, "mime_type", "")).lower()
                        break
                if audio_bytes:
                    break

            if not audio_bytes:
                raise TTSError(f"Gemini TTS returned no audio payload for scene '{scene_id}'.")

            if "pcm" in mime_type or "l16" in mime_type:
                _write_pcm_as_wav(audio_bytes, target_path, sample_rate=24_000)
            else:
                target_path.write_bytes(audio_bytes)
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Gemini TTS failed for scene '{scene_id}': {exc}") from exc

        return _finalize_api_artifact(
            scene_id=scene_id,
            text=cleaned,
            output_path=target_path,
            language=language,
            narration_mode=narration_mode,
            duration_config=self.duration_config,
        )


class OpenAITTSProvider(BaseTTSProvider):
    """Synthesizes speech using OpenAI Audio Speech REST API via `httpx`."""

    def __init__(
        self,
        tts_config: TTSConfig,
        duration_config: DurationConfig,
        model: str = "gpt-4o-mini-tts",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.tts_config = tts_config
        self.duration_config = duration_config
        self.model = model
        self.base_url = base_url.rstrip("/")

    def synthesize(
        self,
        scene_id: str,
        text: str,
        output_path: Optional[Path],
        language: Language,
        narration_mode: NarrationMode,
    ) -> AudioArtifact:
        cleaned = text.strip()
        if not cleaned:
            raise TTSError(f"Cannot synthesize empty narration for scene '{scene_id}'.")
        if output_path is None:
            raise TTSError(f"OpenAITTSProvider requires output_path for scene '{scene_id}'.")

        api_key = _resolve_api_key(
            self.tts_config.api_key_env,
            ("OPENAI_API_KEY",),
            "OpenAI TTS",
        )

        try:
            import httpx
        except ImportError as exc:
            raise TTSError(
                "httpx package is not installed. Install it with `pip install httpx`."
            ) from exc

        configured_voice = self.tts_config.voice_for_language(language).lower()
        voice = configured_voice if configured_voice in _OPENAI_VALID_VOICES else "alloy"

        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        response_format = "wav" if target_path.suffix.lower() == ".wav" else "mp3"

        try:
            response = httpx.post(
                f"{self.base_url}/audio/speech",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "voice": voice,
                    "input": cleaned,
                    "response_format": response_format,
                },
                timeout=90.0,
            )
            response.raise_for_status()
            if not response.content:
                raise TTSError(f"OpenAI TTS returned empty response for scene '{scene_id}'.")
            target_path.write_bytes(response.content)
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"OpenAI TTS failed for scene '{scene_id}': {exc}") from exc

        return _finalize_api_artifact(
            scene_id=scene_id,
            text=cleaned,
            output_path=target_path,
            language=language,
            narration_mode=narration_mode,
            duration_config=self.duration_config,
        )


class ElevenLabsTTSProvider(BaseTTSProvider):
    """Synthesizes speech using ElevenLabs Text-to-Speech REST API via `httpx`."""

    DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"

    def __init__(
        self,
        tts_config: TTSConfig,
        duration_config: DurationConfig,
        model_id: str = "eleven_multilingual_v2",
        base_url: str = "https://api.elevenlabs.io/v1",
    ) -> None:
        self.tts_config = tts_config
        self.duration_config = duration_config
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")

    def synthesize(
        self,
        scene_id: str,
        text: str,
        output_path: Optional[Path],
        language: Language,
        narration_mode: NarrationMode,
    ) -> AudioArtifact:
        cleaned = text.strip()
        if not cleaned:
            raise TTSError(f"Cannot synthesize empty narration for scene '{scene_id}'.")
        if output_path is None:
            raise TTSError(f"ElevenLabsTTSProvider requires output_path for scene '{scene_id}'.")

        api_key = _resolve_api_key(
            self.tts_config.api_key_env,
            ("ELEVENLABS_API_KEY",),
            "ElevenLabs TTS",
        )

        try:
            import httpx
        except ImportError as exc:
            raise TTSError(
                "httpx package is not installed. Install it with `pip install httpx`."
            ) from exc

        configured_voice = self.tts_config.voice_for_language(language)
        voice_id = (
            self.DEFAULT_VOICE_ID
            if "Neural" in configured_voice or not configured_voice
            else configured_voice
        )

        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            response = httpx.post(
                f"{self.base_url}/text-to-speech/{voice_id}",
                headers={
                    "xi-api-key": api_key,
                    "Content-Type": "application/json",
                    "Accept": "audio/mpeg",
                },
                json={
                    "text": cleaned,
                    "model_id": self.model_id,
                },
                timeout=90.0,
            )
            response.raise_for_status()
            if not response.content:
                raise TTSError(f"ElevenLabs TTS returned empty response for scene '{scene_id}'.")
            target_path.write_bytes(response.content)
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"ElevenLabs TTS failed for scene '{scene_id}': {exc}") from exc

        return _finalize_api_artifact(
            scene_id=scene_id,
            text=cleaned,
            output_path=target_path,
            language=language,
            narration_mode=narration_mode,
            duration_config=self.duration_config,
        )
