"""Parallel, cached, self-healing Manim scene renderer."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from paper2tutorial.animation.codegen import ManimCodeGenerator, validate_manim_code
from paper2tutorial.animation.templates import generate_template_script
from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import AnimationRenderError, LLMError, UnsafeCodeError
from paper2tutorial.models import (
    AudioArtifact,
    QualityPreset,
    RenderedScene,
    SceneSpec,
    Storyboard,
    WordTiming,
)

if TYPE_CHECKING:
    from paper2tutorial.llm.base import BaseLLMProvider

logger = logging.getLogger(__name__)

_QUALITY_FLAGS: dict[QualityPreset, str] = {
    "low": "-ql",
    "medium": "-qm",
    "high": "-qh",
}

_HYBRID_CUSTOM_VISUAL_TYPES: frozenset[str] = frozenset(
    {"custom_manim", "math_derivation", "architecture", "flowchart"}
)


class SceneRenderer:
    """Renders Manim tutorial scenes with deterministic SHA256 caching and self-healing fallback."""

    def __init__(
        self,
        config: PipelineConfig,
        llm: Optional[BaseLLMProvider] = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.codegen = ManimCodeGenerator(llm=llm, config=config) if llm is not None else None

    def compute_cache_key(
        self,
        scene: SceneSpec,
        duration_sec: float,
        show_captions: bool,
        caption_segments: list[WordTiming],
    ) -> str:
        """Compute a deterministic SHA256 cache key for a rendered scene configuration."""
        payload = {
            "scene": scene.model_dump(mode="json"),
            "duration_sec": round(float(duration_sec), 3),
            "theme": self.config.animation.theme,
            "quality": self.config.animation.quality,
            "fps": self.config.animation.fps,
            "mode": self.config.animation.mode,
            "show_captions": bool(show_captions),
            "caption_segments": [seg.model_dump(mode="json") for seg in caption_segments],
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_video_path(self, cache_key: str) -> Path:
        return Path(self.config.cache_dir) / "rendered_scenes" / f"{cache_key}.mp4"

    def _should_use_llm_codegen(self, scene: SceneSpec) -> bool:
        return (
            self.config.animation.mode == "hybrid"
            and self.codegen is not None
            and self.config.llm.provider != "mock"
            and scene.visual_type in _HYBRID_CUSTOM_VISUAL_TYPES
        )

    def _build_subprocess_env(self) -> dict[str, str]:
        """Ensure ``paper2tutorial`` is importable inside the Manim subprocess."""
        env = os.environ.copy()
        package_root = str(Path(__file__).resolve().parents[2])
        existing = env.get("PYTHONPATH", "")
        parts = [p for p in existing.split(os.pathsep) if p]
        if package_root not in parts:
            parts.insert(0, package_root)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        return env

    def _locate_rendered_mp4(self, media_dir: Path, expected_output: Path) -> Optional[Path]:
        """Find the rendered scene MP4 produced by Manim."""
        if expected_output.is_file() and expected_output.stat().st_size > 0:
            return expected_output

        candidates = [
            p
            for p in media_dir.rglob("*.mp4")
            if "partial_movie_files" not in p.parts and p.stat().st_size > 0
        ]
        if not candidates:
            return None
        # Prefer exact stem match or most recently modified file
        exact = [p for p in candidates if p.name == expected_output.name]
        if exact:
            return exact[0]
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    def _run_manim(
        self,
        script_path: Path,
        media_dir: Path,
        target_video_path: Path,
    ) -> Path:
        """Invoke Manim CLI in a subprocess and move/copy the resulting MP4 to ``target_video_path``."""
        quality_flag = _QUALITY_FLAGS[self.config.animation.quality]
        media_dir.mkdir(parents=True, exist_ok=True)
        target_video_path.parent.mkdir(parents=True, exist_ok=True)

        output_name = target_video_path.name
        cmd = [
            sys.executable,
            "-m",
            "manim",
            "render",
            quality_flag,
            "--fps",
            str(self.config.animation.fps),
            "--media_dir",
            str(media_dir),
            "--output_file",
            output_name,
            str(script_path),
            "TutorialScene",
        ]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=self._build_subprocess_env(),
            check=False,
        )

        if proc.returncode != 0:
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-3000:]
            raise AnimationRenderError(
                f"Manim failed (exit {proc.returncode}) for '{script_path.name}':\n{err_tail}"
            )

        found = self._locate_rendered_mp4(media_dir, target_video_path)
        if found is None:
            raise AnimationRenderError(
                f"Manim exited 0 for '{script_path.name}', but no output .mp4 was found in '{media_dir}'."
            )

        if found.resolve() != target_video_path.resolve():
            shutil.copy2(found, target_video_path)
        return target_video_path

    def render_scene(
        self,
        scene: SceneSpec,
        duration_sec: float,
        output_dir: Path,
        show_captions: bool = False,
        caption_segments: Optional[list[WordTiming]] = None,
    ) -> RenderedScene:
        """Render a single ``SceneSpec`` to MP4, using cache, LLM self-healing, or templates."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        scripts_dir = output_dir / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)

        segments = list(caption_segments or [])
        duration = max(1.0, float(duration_sec))
        target_video_path = output_dir / f"{scene.scene_id}.mp4"
        script_path = scripts_dir / f"{scene.scene_id}.py"

        cache_key = self.compute_cache_key(
            scene=scene,
            duration_sec=duration,
            show_captions=show_captions,
            caption_segments=segments,
        )
        cached_video = self._cache_video_path(cache_key)

        if self.config.resume and cached_video.is_file() and cached_video.stat().st_size > 0:
            if cached_video.resolve() != target_video_path.resolve():
                shutil.copy2(cached_video, target_video_path)
            logger.info("Cache hit for scene %s (%s)", scene.scene_id, cache_key[:12])
            return RenderedScene(
                scene_id=scene.scene_id,
                video_path=str(target_video_path),
                duration_sec=duration,
                used_fallback=False,
                retry_count=0,
                manim_script_path=str(script_path) if script_path.exists() else "",
                cache_hit=True,
            )

        media_dir = output_dir / "manim_media" / scene.scene_id
        retry_count = 0
        used_fallback = False

        if self._should_use_llm_codegen(scene):
            rendered_custom = False
            current_code: Optional[str] = None
            last_error = ""

            # Initial attempt: use pre-supplied custom_manim_code or ask LLM to generate
            try:
                if scene.custom_manim_code and scene.custom_manim_code.strip():
                    validate_manim_code(scene.custom_manim_code)
                    current_code = scene.custom_manim_code
                else:
                    assert self.codegen is not None
                    current_code = self.codegen.generate_scene_code(
                        scene=scene,
                        duration_sec=duration,
                        show_captions=show_captions,
                        caption_segments=segments,
                    )
                script_path.write_text(current_code, encoding="utf-8")
                self._run_manim(script_path, media_dir, target_video_path)
                rendered_custom = True
            except (UnsafeCodeError, AnimationRenderError, LLMError) as exc:
                last_error = str(exc)
                logger.warning(
                    "Initial custom Manim attempt failed for scene %s: %s",
                    scene.scene_id,
                    last_error[:300],
                )

            # Self-healing retry loop via LLM repair
            max_retries = self.config.animation.max_retries
            while not rendered_custom and retry_count < max_retries:
                retry_count += 1
                try:
                    assert self.codegen is not None
                    if current_code:
                        current_code = self.codegen.repair_scene_code(
                            code=current_code,
                            error_traceback=last_error,
                            scene=scene,
                            duration_sec=duration,
                        )
                    else:
                        current_code = self.codegen.generate_scene_code(
                            scene=scene,
                            duration_sec=duration,
                            show_captions=show_captions,
                            caption_segments=segments,
                        )
                    script_path.write_text(current_code, encoding="utf-8")
                    self._run_manim(script_path, media_dir, target_video_path)
                    rendered_custom = True
                except (UnsafeCodeError, AnimationRenderError, LLMError) as exc:
                    last_error = str(exc)
                    logger.warning(
                        "Self-healing retry %d/%d failed for scene %s: %s",
                        retry_count,
                        max_retries,
                        scene.scene_id,
                        last_error[:300],
                    )

            if not rendered_custom:
                logger.warning(
                    "Falling back to deterministic template for scene %s after %d retries.",
                    scene.scene_id,
                    retry_count,
                )
                used_fallback = True
                template_code = generate_template_script(
                    scene=scene,
                    duration_sec=duration,
                    theme=self.config.animation.theme,
                    show_captions=show_captions,
                    caption_segments=segments,
                )
                script_path.write_text(template_code, encoding="utf-8")
                self._run_manim(script_path, media_dir, target_video_path)
        else:
            template_code = generate_template_script(
                scene=scene,
                duration_sec=duration,
                theme=self.config.animation.theme,
                show_captions=show_captions,
                caption_segments=segments,
            )
            script_path.write_text(template_code, encoding="utf-8")
            self._run_manim(script_path, media_dir, target_video_path)

        # Persist to cache for future resume runs
        try:
            cached_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target_video_path, cached_video)
        except OSError as exc:
            logger.debug("Could not write cache file %s: %s", cached_video, exc)

        return RenderedScene(
            scene_id=scene.scene_id,
            video_path=str(target_video_path),
            duration_sec=duration,
            used_fallback=used_fallback,
            retry_count=retry_count,
            manim_script_path=str(script_path),
            cache_hit=False,
        )

    def _resolve_show_captions(self, storyboard: Storyboard) -> bool:
        if self.config.animation.show_caption_banner is not None:
            return self.config.animation.show_caption_banner
        return (
            self.config.should_show_on_screen_text()
            or storyboard.narration_mode in ("text", "voice_and_text")
        )

    def render_all(
        self,
        storyboard: Storyboard,
        audio_artifacts: list[AudioArtifact],
        output_dir: Path,
    ) -> list[RenderedScene]:
        """Render all scenes in ``storyboard`` concurrently and return them in storyboard order."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_by_scene: dict[str, AudioArtifact] = {
            art.scene_id: art for art in audio_artifacts
        }
        show_captions = self._resolve_show_captions(storyboard)

        if not storyboard.scenes:
            return []

        results_by_index: dict[int, RenderedScene] = {}
        max_workers = max(1, min(self.config.animation.max_workers, len(storyboard.scenes)))

        def _task(idx: int, scene: SceneSpec) -> tuple[int, RenderedScene]:
            audio = audio_by_scene.get(scene.scene_id)
            if audio is not None:
                duration_sec = audio.duration_sec
                caption_segments = audio.caption_segments
            else:
                duration_sec = scene.effective_duration_sec or scene.target_duration_sec
                caption_segments = []

            rendered = self.render_scene(
                scene=scene,
                duration_sec=duration_sec,
                output_dir=output_dir,
                show_captions=show_captions,
                caption_segments=caption_segments,
            )
            return idx, rendered

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(_task, idx, scene)
                for idx, scene in enumerate(storyboard.scenes)
            ]
            for fut in as_completed(futures):
                idx, rendered = fut.result()
                results_by_index[idx] = rendered

        return [results_by_index[i] for i in range(len(storyboard.scenes))]
