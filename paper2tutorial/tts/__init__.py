"""TTS synthesis, silent text-only timing, and SRT subtitle generation package."""

from paper2tutorial.tts.api_providers import (
    ElevenLabsTTSProvider,
    GeminiTTSProvider,
    OpenAITTSProvider,
)
from paper2tutorial.tts.base import BaseTTSProvider
from paper2tutorial.tts.edge_provider import EdgeTTSProvider
from paper2tutorial.tts.factory import create_tts_provider, synthesize_storyboard_audio
from paper2tutorial.tts.mock_provider import SilentTextTimingProvider
from paper2tutorial.tts.subtitles import generate_srt

__all__ = [
    "BaseTTSProvider",
    "EdgeTTSProvider",
    "GeminiTTSProvider",
    "OpenAITTSProvider",
    "ElevenLabsTTSProvider",
    "SilentTextTimingProvider",
    "create_tts_provider",
    "synthesize_storyboard_audio",
    "generate_srt",
]
