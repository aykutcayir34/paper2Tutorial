"""Resumable end-to-end pipeline orchestrator for paper2Tutorial."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Callable, Optional

from paper2tutorial.analysis import PaperAnalyzer
from paper2tutorial.animation import SceneRenderer
from paper2tutorial.composition import VideoComposer
from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import DurationBudgetError
from paper2tutorial.ingestion import load_paper
from paper2tutorial.llm import BaseLLMProvider, create_llm_provider
from paper2tutorial.models import (
    AudioArtifact,
    PaperAnalysis,
    PaperDocument,
    PipelineResult,
    Storyboard,
    WordTiming,
)
from paper2tutorial.planning import StoryboardPlanner
from paper2tutorial.tts import generate_srt, synthesize_storyboard_audio

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, str], None]

_TURKISH_CHAR_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "c",
        "ğ": "g",
        "Ğ": "g",
        "ı": "i",
        "İ": "i",
        "ö": "o",
        "Ö": "o",
        "ş": "s",
        "Ş": "s",
        "ü": "u",
        "Ü": "u",
    }
)


def _slugify(text: str, max_len: int = 60) -> str:
    """Convert an arbitrary paper title into a clean ASCII filename slug."""
    normalized = text.translate(_TURKISH_CHAR_MAP).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    slug = slug[:max_len].strip("_")
    return slug or "tutorial"


def _scale_timings(timings: list[WordTiming], scale: float) -> list[WordTiming]:
    """Proportionally rescale WordTiming timestamps when silent reading duration is adjusted."""
    return [
        WordTiming(
            text=item.text,
            start_sec=round(item.start_sec * scale, 3),
            end_sec=round(item.end_sec * scale, 3),
        )
        for item in timings
    ]


class Paper2TutorialPipeline:
    """Orchestrates ingestion, analysis, storyboarding, TTS/timing, Manim rendering, and FFmpeg composition.

    Checkpoints saved inside `config.work_dir`:
    - `paper.json`: Normalized `PaperDocument`
    - `analysis.json`: Structured `PaperAnalysis`
    - `storyboard.json`: Editable `Storyboard`
    - `audio/`: Per-scene audio files (or silent WAVs)
    - `subtitles.srt`: Full-video SRT subtitles
    - `scenes/`: Per-scene Manim scripts and rendered videos
    - `clips/`: Per-scene muxed MP4 clips and FFmpeg concat manifest
    - `manifest.json`: Final `PipelineResult` JSON summary
    """

    def __init__(
        self,
        config: PipelineConfig,
        llm: Optional[BaseLLMProvider] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> None:
        self.config = config
        self._llm = llm
        self._progress_callback = progress_callback
        self.work_dir = Path(config.work_dir)
        self.output_dir = Path(config.output_dir)
        self.cache_dir = Path(config.cache_dir)

    def _notify(self, stage: str, message: str) -> None:
        logger.info("[%s] %s", stage, message)
        if self._progress_callback is not None:
            self._progress_callback(stage, message)

    def _get_llm(self) -> BaseLLMProvider:
        if self._llm is None:
            self._llm = create_llm_provider(self.config.llm)
        return self._llm

    @staticmethod
    def _apply_audio_durations(
        storyboard: Storyboard, audio_artifacts: list[AudioArtifact]
    ) -> None:
        """Synchronize actual and effective scene durations from synthesized AudioArtifacts."""
        by_id = {artifact.scene_id: artifact for artifact in audio_artifacts}
        for scene in storyboard.scenes:
            artifact = by_id.get(scene.scene_id)
            if artifact is not None:
                dur = round(float(artifact.duration_sec), 3)
                scene.actual_audio_duration_sec = dur
                scene.effective_duration_sec = dur

    def plan_only(
        self,
        source: str | Path,
        storyboard_out: Optional[Path] = None,
    ) -> Storyboard:
        """Run Ingestion -> Analysis -> Storyboard planning and persist JSON checkpoints.

        When `config.resume` is True, existing `paper.json`, `analysis.json`, and
        `storyboard.json` checkpoints in `work_dir` are reused cleanly.

        Args:
            source: Path to PDF/Markdown/TXT paper, arXiv ID, or arXiv URL.
            storyboard_out: Optional extra output path to write `storyboard.json`.

        Returns:
            The planned `Storyboard`.
        """
        self.work_dir.mkdir(parents=True, exist_ok=True)
        paper_path = self.work_dir / "paper.json"
        analysis_path = self.work_dir / "analysis.json"
        default_sb_path = self.work_dir / "storyboard.json"
        target_sb_path = Path(storyboard_out) if storyboard_out is not None else default_sb_path

        # Stage 1: Ingestion
        if self.config.resume and paper_path.exists():
            self._notify("ingestion", f"Resuming from checkpoint: {paper_path}")
            paper = PaperDocument.model_validate_json(paper_path.read_text(encoding="utf-8"))
        else:
            self._notify("ingestion", f"Loading paper from: {source}")
            paper = load_paper(source, cache_dir=self.cache_dir)
            paper_path.write_text(paper.model_dump_json(indent=2), encoding="utf-8")
            self._notify(
                "ingestion",
                f"Ingested '{paper.title}' ({paper.word_count} words, {len(paper.sections)} sections)",
            )

        # Stage 2: Pedagogical Analysis
        if self.config.resume and analysis_path.exists():
            self._notify("analysis", f"Resuming from checkpoint: {analysis_path}")
            analysis = PaperAnalysis.model_validate_json(analysis_path.read_text(encoding="utf-8"))
        else:
            self._notify(
                "analysis",
                f"Analyzing paper in language='{self.config.language}' via {self.config.llm.provider}",
            )
            analyzer = PaperAnalyzer(self._get_llm())
            analysis = analyzer.analyze(paper, language=self.config.language)
            analysis_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
            self._notify(
                "analysis",
                f"Analysis complete ({len(analysis.key_equations)} equations, "
                f"{len(analysis.benchmark_metrics)} metrics)",
            )

        # Stage 3: Storyboard Planning
        if self.config.resume and target_sb_path.exists():
            self._notify("planning", f"Resuming from checkpoint: {target_sb_path}")
            storyboard = Storyboard.model_validate_json(
                target_sb_path.read_text(encoding="utf-8")
            )
        elif self.config.resume and default_sb_path.exists():
            self._notify("planning", f"Resuming from checkpoint: {default_sb_path}")
            storyboard = Storyboard.model_validate_json(
                default_sb_path.read_text(encoding="utf-8")
            )
            if target_sb_path.resolve() != default_sb_path.resolve():
                target_sb_path.parent.mkdir(parents=True, exist_ok=True)
                target_sb_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")
        else:
            self._notify(
                "planning",
                f"Planning storyboard (mode={self.config.narration_mode}, "
                f"target={self.config.duration.target_sec:.0f}s)",
            )
            planner = StoryboardPlanner(self._get_llm(), self.config)
            storyboard = planner.create_storyboard(analysis)
            sb_json = storyboard.model_dump_json(indent=2)
            default_sb_path.write_text(sb_json, encoding="utf-8")
            if target_sb_path.resolve() != default_sb_path.resolve():
                target_sb_path.parent.mkdir(parents=True, exist_ok=True)
                target_sb_path.write_text(sb_json, encoding="utf-8")
            self._notify(
                "planning",
                f"Planned {len(storyboard.scenes)} scenes "
                f"(target total={storyboard.total_target_duration_sec:.1f}s)",
            )

        return storyboard

    def _enforce_duration_bounds(
        self,
        storyboard: Storyboard,
        audio_artifacts: list[AudioArtifact],
        audio_dir: Path,
    ) -> tuple[Storyboard, list[AudioArtifact]]:
        """Ensure total duration stays strictly within `[min_sec, max_sec]` via up to 2 rebalance passes."""
        min_sec = self.config.duration.min_sec
        max_sec = self.config.duration.max_sec

        for pass_idx in range(2):
            total_dur = round(sum(a.duration_sec for a in audio_artifacts), 3)
            if min_sec <= total_dur <= max_sec:
                return storyboard, audio_artifacts

            self._notify(
                "rebalance",
                f"Pass {pass_idx + 1}/2: duration {total_dur:.1f}s outside "
                f"[{min_sec:.0f}s, {max_sec:.0f}s]; rebalancing storyboard...",
            )
            actual_durations = {a.scene_id: a.duration_sec for a in audio_artifacts}
            planner = StoryboardPlanner(self._get_llm(), self.config)
            storyboard, modified_ids = planner.rebalance_storyboard(storyboard, actual_durations)

            if not modified_ids:
                break

            existing_by_id = {a.scene_id: a for a in audio_artifacts}
            modified_set = set(modified_ids)
            to_resynthesize = [
                scene
                for scene in storyboard.scenes
                if scene.scene_id in modified_set or scene.scene_id not in existing_by_id
            ]
            if to_resynthesize:
                sub_sb = storyboard.model_copy(update={"scenes": to_resynthesize})
                updated = synthesize_storyboard_audio(sub_sb, self.config, audio_dir)
                for art in updated:
                    existing_by_id[art.scene_id] = art

            audio_artifacts = [existing_by_id[scene.scene_id] for scene in storyboard.scenes]
            self._apply_audio_durations(storyboard, audio_artifacts)

        # Final post-rebalance verification & gentle clamping for minor TTS/reading drift.
        total_dur = round(sum(a.duration_sec for a in audio_artifacts), 3)
        if total_dur < min_sec:
            deficit = min_sec - total_dur
            if deficit <= 30.0 and audio_artifacts:
                # Distribute modest visual breathing room across scenes so total >= min_sec.
                extra_per_scene = (deficit + 0.5) / len(audio_artifacts)
                adjusted: list[AudioArtifact] = []
                for art in audio_artifacts:
                    adjusted.append(
                        art.model_copy(
                            update={"duration_sec": round(art.duration_sec + extra_per_scene, 3)}
                        )
                    )
                audio_artifacts = adjusted
                self._apply_audio_durations(storyboard, audio_artifacts)
                self._notify(
                    "rebalance",
                    f"Added {extra_per_scene:.2f}s visual breathing room per scene "
                    f"(new total={sum(a.duration_sec for a in audio_artifacts):.1f}s).",
                )
            else:
                raise DurationBudgetError(
                    f"Total effective duration ({total_dur:.1f}s) is below minimum "
                    f"({min_sec:.1f}s) after rebalancing."
                )
        elif total_dur > max_sec:
            excess = total_dur - max_sec
            all_silent = all(not a.has_voice for a in audio_artifacts)
            if all_silent and excess <= max_sec * 0.15 and audio_artifacts:
                target_total = max_sec - 0.5
                scale = target_total / total_dur
                adjusted = []
                for art in audio_artifacts:
                    new_dur = max(2.0, round(art.duration_sec * scale, 3))
                    actual_scale = new_dur / art.duration_sec
                    adjusted.append(
                        art.model_copy(
                            update={
                                "duration_sec": new_dur,
                                "word_timings": _scale_timings(art.word_timings, actual_scale),
                                "caption_segments": _scale_timings(
                                    art.caption_segments, actual_scale
                                ),
                            }
                        )
                    )
                audio_artifacts = adjusted
                self._apply_audio_durations(storyboard, audio_artifacts)
                final_total = round(sum(a.duration_sec for a in audio_artifacts), 3)
                if final_total > max_sec:
                    raise DurationBudgetError(
                        f"Total effective duration ({final_total:.1f}s) exceeds maximum "
                        f"({max_sec:.1f}s) after scaling."
                    )
                self._notify(
                    "rebalance",
                    f"Scaled silent reading durations cleanly to {final_total:.1f}s.",
                )
            else:
                raise DurationBudgetError(
                    f"Total effective duration ({total_dur:.1f}s) exceeds maximum "
                    f"({max_sec:.1f}s) after rebalancing."
                )

        return storyboard, audio_artifacts

    def render_from_storyboard(
        self,
        storyboard: Storyboard,
        output_video_path: Optional[Path] = None,
    ) -> PipelineResult:
        """Synthesize audio/timings, enforce 3-10 min duration bounds, render Manim scenes, and compose MP4.

        Args:
            storyboard: Planned (or manually edited) `Storyboard`.
            output_video_path: Optional destination MP4 path. Defaults to
                `<output_dir>/<paper_slug>_<lang>_<narration_mode>.mp4`.

        Returns:
            `PipelineResult` written to `work_dir/manifest.json`.
        """
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        audio_dir = self.work_dir / "audio"
        scenes_dir = self.work_dir / "scenes"
        clips_dir = self.work_dir / "clips"
        audio_dir.mkdir(parents=True, exist_ok=True)
        scenes_dir.mkdir(parents=True, exist_ok=True)
        clips_dir.mkdir(parents=True, exist_ok=True)

        sb = storyboard.model_copy(deep=True)

        # Step 1: Audio / Text-Timing Synthesis
        self._notify(
            "tts",
            f"Synthesizing timing/audio for {len(sb.scenes)} scenes "
            f"(narration_mode={self.config.narration_mode}, tts={self.config.tts.provider})",
        )
        audio_artifacts = synthesize_storyboard_audio(sb, self.config, audio_dir)
        self._apply_audio_durations(sb, audio_artifacts)

        # Step 2: Enforce [min_sec, max_sec] duration bounds (up to 2 rebalance passes)
        sb, audio_artifacts = self._enforce_duration_bounds(sb, audio_artifacts, audio_dir)

        # Persist finalized storyboard checkpoint with actual durations
        (self.work_dir / "storyboard.json").write_text(
            sb.model_dump_json(indent=2), encoding="utf-8"
        )

        # Step 3: Generate SRT subtitles
        work_srt_path = self.work_dir / "subtitles.srt"
        self._notify("subtitles", f"Generating SRT subtitles at {work_srt_path}")
        generate_srt(audio_artifacts, scene_padding_sec=0.0, output_path=work_srt_path)

        # Step 4: Render Manim scenes
        self._notify(
            "animation",
            f"Rendering {len(sb.scenes)} scenes (mode={self.config.animation.mode}, "
            f"theme={self.config.animation.theme}, quality={self.config.animation.quality})",
        )
        renderer_llm: Optional[BaseLLMProvider] = self._llm
        if renderer_llm is None and self.config.animation.mode == "hybrid":
            renderer_llm = self._get_llm()
        renderer = SceneRenderer(self.config, llm=renderer_llm)
        rendered_scenes = renderer.render_all(sb, audio_artifacts, scenes_dir)

        # Step 5: Compose final MP4 with FFmpeg
        if output_video_path is not None:
            final_video_target = Path(output_video_path)
        else:
            slug = _slugify(sb.paper_title)
            final_video_target = (
                self.output_dir / f"{slug}_{sb.language}_{sb.narration_mode}.mp4"
            )

        self._notify("composition", f"Composing final MP4 at {final_video_target}")
        composer = VideoComposer(self.config)
        final_path, media_info = composer.compose(
            rendered_scenes=rendered_scenes,
            audio_artifacts=audio_artifacts,
            subtitles_path=work_srt_path,
            output_video_path=final_video_target,
            work_dir=self.work_dir,
        )

        # Copy SRT sidecar alongside the final MP4 for automatic player loading
        final_srt_path: Optional[Path] = None
        if work_srt_path.exists():
            sidecar = final_path.with_suffix(".srt")
            if sidecar.resolve() != work_srt_path.resolve():
                shutil.copy2(work_srt_path, sidecar)
            final_srt_path = sidecar

        # Step 6: Write manifest.json and return PipelineResult
        manifest_path = self.work_dir / "manifest.json"
        result = PipelineResult(
            work_dir=str(self.work_dir.resolve()),
            final_video_path=str(final_path.resolve()),
            subtitles_path=str(final_srt_path.resolve()) if final_srt_path else None,
            manifest_path=str(manifest_path.resolve()),
            total_duration_sec=round(media_info.duration_sec, 3),
            language=sb.language,
            narration_mode=sb.narration_mode,
            scene_count=len(rendered_scenes),
            scenes=rendered_scenes,
        )
        manifest_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        self._notify(
            "complete",
            f"Video ready: {final_path} ({result.total_duration_sec:.1f}s, "
            f"{result.scene_count} scenes)",
        )
        return result

    def run(
        self,
        source: str | Path,
        output_video_path: Optional[Path] = None,
    ) -> PipelineResult:
        """Run the full paper-to-video pipeline from source paper to final MP4."""
        storyboard = self.plan_only(source)
        return self.render_from_storyboard(storyboard, output_video_path=output_video_path)
