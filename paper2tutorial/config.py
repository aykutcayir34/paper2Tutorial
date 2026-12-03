"""Unified YAML + environment + CLI configuration for paper2Tutorial."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

from paper2tutorial.models import Language, NarrationMode, QualityPreset, RenderMode, ThemeName

LLMProviderName = Literal["gemini", "openai", "anthropic", "mock"]
TTSProviderName = Literal["edge", "gemini", "openai", "elevenlabs", "silent"]


class LLMConfig(BaseModel):
    """Configuration for LLM provider used in analysis, storyboarding, and Manim codegen."""

    provider: LLMProviderName = "gemini"
    model: Optional[str] = None
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=256)

    def resolved_model(self) -> str:
        if self.model:
            return self.model
        defaults = {
            "gemini": "gemini-2.5-flash",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-sonnet-latest",
            "mock": "mock-deterministic-v1",
        }
        return defaults[self.provider]


class TTSConfig(BaseModel):
    """Configuration for voiceover synthesis (used when narration_mode includes voice)."""

    provider: TTSProviderName = "edge"
    voice_tr: str = "tr-TR-AhmetNeural"
    voice_en: str = "en-US-AndrewNeural"
    rate: str = "+0%"
    api_key_env: Optional[str] = None

    def voice_for_language(self, language: Language) -> str:
        return self.voice_tr if language == "tr" else self.voice_en


class DurationConfig(BaseModel):
    """Duration constraints ensuring videos stay within 3-10 minutes (180-600s)."""

    target_sec: float = Field(default=300.0, gt=0)
    min_sec: float = Field(default=180.0, gt=0)
    max_sec: float = Field(default=600.0, gt=0)
    scene_padding_sec: float = Field(default=0.8, ge=0.0, le=5.0)
    speaking_wpm_tr: float = Field(default=130.0, ge=80.0, le=220.0)
    speaking_wpm_en: float = Field(default=150.0, ge=90.0, le=240.0)
    reading_wpm_tr: float = Field(default=145.0, ge=80.0, le=260.0)
    reading_wpm_en: float = Field(default=165.0, ge=90.0, le=280.0)
    allow_short_test: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> "DurationConfig":
        if not self.allow_short_test:
            if self.min_sec < 180.0:
                raise ValueError("min_sec must be at least 180 seconds (3 minutes).")
            if self.max_sec > 600.0:
                raise ValueError("max_sec must be at most 600 seconds (10 minutes).")
        if self.min_sec > self.max_sec:
            raise ValueError("min_sec cannot exceed max_sec.")
        if not (self.min_sec <= self.target_sec <= self.max_sec):
            raise ValueError(
                f"target_sec ({self.target_sec}) must lie between min_sec ({self.min_sec}) "
                f"and max_sec ({self.max_sec})."
            )
        return self

    def effective_wpm(self, language: Language, narration_mode: NarrationMode) -> float:
        if narration_mode == "text":
            return self.reading_wpm_tr if language == "tr" else self.reading_wpm_en
        return self.speaking_wpm_tr if language == "tr" else self.speaking_wpm_en


class AnimationConfig(BaseModel):
    """Manim rendering and visual style configuration."""

    mode: RenderMode = "hybrid"
    theme: ThemeName = "3b1b_dark"
    quality: QualityPreset = "medium"
    fps: int = Field(default=30, ge=15, le=60)
    max_retries: int = Field(default=3, ge=0, le=6)
    max_workers: int = Field(default=2, ge=1, le=8)
    show_caption_banner: Optional[bool] = None

    def resolution(self) -> tuple[int, int]:
        presets = {
            "low": (854, 480),
            "medium": (1280, 720),
            "high": (1920, 1080),
        }
        return presets[self.quality]


class CompositionConfig(BaseModel):
    """FFmpeg composition, audio normalization, subtitles, and background music config."""

    burn_subtitles: Optional[bool] = None
    bgm_path: Optional[str] = None
    bgm_volume_db: float = Field(default=-24.0, ge=-45.0, le=-6.0)
    audio_lufs: float = Field(default=-16.0, ge=-24.0, le=-10.0)
    crossfade_sec: float = Field(default=0.0, ge=0.0, le=2.0)


class PipelineConfig(BaseModel):
    """Top-level reusable configuration for paper2Tutorial."""

    language: Language = "tr"
    narration_mode: NarrationMode = "voice"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    duration: DurationConfig = Field(default_factory=DurationConfig)
    animation: AnimationConfig = Field(default_factory=AnimationConfig)
    composition: CompositionConfig = Field(default_factory=CompositionConfig)
    work_dir: str = "work"
    output_dir: str = "output"
    cache_dir: str = ".paper2tutorial_cache"
    resume: bool = True

    def should_show_on_screen_text(self) -> bool:
        """Whether animated text captions should be displayed directly in the video."""
        if self.animation.show_caption_banner is not None:
            return self.animation.show_caption_banner
        return self.narration_mode in ("text", "voice_and_text")

    def should_burn_subtitles(self) -> bool:
        """Whether FFmpeg should burn SRT subtitles into the final MP4."""
        if self.composition.burn_subtitles is not None:
            return self.composition.burn_subtitles
        # In text mode, on-screen Manim captions handle narration cleanly unless user explicitly asks for burned SRT.
        return False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_yaml_str(), encoding="utf-8")
        return target

    def to_yaml_str(self) -> str:
        return yaml.safe_dump(
            self.model_dump(mode="json", exclude_none=False),
            sort_keys=False,
            allow_unicode=True,
        )
