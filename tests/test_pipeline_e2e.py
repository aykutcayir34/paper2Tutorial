"""End-to-end pipeline and CLI tests for paper2Tutorial."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import pytest
from typer.testing import CliRunner

from paper2tutorial.cli import app
from paper2tutorial.composition.probe import MediaInfo, probe_media
from paper2tutorial.config import PipelineConfig
from paper2tutorial.models import AudioArtifact, PipelineResult, RenderedScene, Storyboard
from paper2tutorial.pipeline import Paper2TutorialPipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PAPER = REPO_ROOT / "examples" / "attention_mini_paper.md"
HAS_MANIM_AND_FFMPEG = bool(shutil.which("manim") and shutil.which("ffmpeg") and shutil.which("ffprobe"))

runner = CliRunner()


def _install_fast_render_and_compose_mocks(
    monkeypatch: pytest.MonkeyPatch,
    captured_artifacts: list[list[AudioArtifact]],
) -> None:
    """Mock heavy Manim rendering & FFmpeg composition for fast deterministic unit tests."""

    class _FakeRenderer:
        def __init__(self, config: PipelineConfig, llm=None) -> None:
            self.config = config

        def render_all(
            self,
            storyboard: Storyboard,
            audio_artifacts: list[AudioArtifact],
            output_dir: Path,
        ) -> list[RenderedScene]:
            output_dir.mkdir(parents=True, exist_ok=True)
            by_id = {a.scene_id: a for a in audio_artifacts}
            rendered: list[RenderedScene] = []
            for scene in storyboard.scenes:
                art = by_id[scene.scene_id]
                vid = output_dir / f"{scene.scene_id}.mp4"
                vid.write_bytes(b"fake-mp4-bytes")
                rendered.append(
                    RenderedScene(
                        scene_id=scene.scene_id,
                        video_path=str(vid),
                        duration_sec=art.duration_sec,
                        used_fallback=False,
                        retry_count=0,
                        manim_script_path=str(output_dir / f"{scene.scene_id}.py"),
                    )
                )
            return rendered

    class _FakeComposer:
        def __init__(self, config: PipelineConfig) -> None:
            self.config = config

        def compose(
            self,
            rendered_scenes: list[RenderedScene],
            audio_artifacts: list[AudioArtifact],
            subtitles_path: Optional[Path],
            output_video_path: Path,
            work_dir: Path,
        ) -> tuple[Path, MediaInfo]:
            captured_artifacts.append(list(audio_artifacts))
            output_video_path.parent.mkdir(parents=True, exist_ok=True)
            output_video_path.write_bytes(b"fake-final-mp4")
            total_dur = round(sum(a.duration_sec for a in audio_artifacts), 3)
            w, h = self.config.animation.resolution()
            return output_video_path, MediaInfo(
                duration_sec=total_dur,
                width=w,
                height=h,
                fps=float(self.config.animation.fps),
                has_video=True,
                has_audio=True,
                video_codec="h264",
                audio_codec="aac",
            )

    monkeypatch.setattr("paper2tutorial.pipeline.SceneRenderer", _FakeRenderer)
    monkeypatch.setattr("paper2tutorial.pipeline.VideoComposer", _FakeComposer)


def test_cli_init_config_and_overwrite_guard(tmp_path: Path) -> None:
    cfg_path = tmp_path / "starter.yaml"
    res = runner.invoke(app, ["init-config", "-o", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert cfg_path.exists()

    loaded = PipelineConfig.from_yaml(cfg_path)
    assert loaded.duration.min_sec == 180.0
    assert loaded.duration.max_sec == 600.0

    # Without --force, second invocation should refuse to overwrite
    res_dup = runner.invoke(app, ["init-config", "-o", str(cfg_path)])
    assert res_dup.exit_code != 0

    # With --force, overwrite succeeds
    res_force = runner.invoke(app, ["init-config", "-o", str(cfg_path), "--force"])
    assert res_force.exit_code == 0


def test_cli_doctor() -> None:
    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0, res.output
    assert "ffmpeg" in res.output
    assert "ffprobe" in res.output
    assert "GEMINI_API_KEY" in res.output


def test_cli_plan_only_sample_paper(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    sb_out = tmp_path / "custom_storyboard.json"

    res = runner.invoke(
        app,
        [
            "plan-only",
            str(SAMPLE_PAPER),
            "--llm",
            "mock",
            "--lang",
            "tr",
            "--duration",
            "240",
            "--work-dir",
            str(work_dir),
            "-o",
            str(sb_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert sb_out.exists()
    assert (work_dir / "paper.json").exists()
    assert (work_dir / "analysis.json").exists()
    assert (work_dir / "storyboard.json").exists()

    sb = Storyboard.model_validate_json(sb_out.read_text(encoding="utf-8"))
    assert sb.language == "tr"
    assert len(sb.scenes) >= 5
    assert 180.0 <= sb.total_target_duration_sec <= 600.0


def test_pipeline_voice_mode_and_resume_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[list[AudioArtifact]] = []
    _install_fast_render_and_compose_mocks(monkeypatch, captured)

    cfg = PipelineConfig(
        language="tr",
        narration_mode="voice",
        work_dir=str(tmp_path / "work"),
        output_dir=str(tmp_path / "output"),
        cache_dir=str(tmp_path / "cache"),
        resume=True,
    )
    cfg.llm.provider = "mock"
    cfg.tts.provider = "silent"
    cfg.duration.target_sec = 240.0

    pipeline = Paper2TutorialPipeline(cfg)
    result = pipeline.run(SAMPLE_PAPER)

    assert isinstance(result, PipelineResult)
    assert Path(result.final_video_path).exists()
    assert Path(result.manifest_path).exists()
    assert result.subtitles_path is not None and Path(result.subtitles_path).exists()
    assert result.language == "tr"
    assert result.narration_mode == "voice"
    assert 180.0 <= result.total_duration_sec <= 600.0
    assert result.scene_count >= 5

    # Verify checkpoints exist and resume skips re-ingesting/re-analyzing
    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("Checkpoint should have been resumed instead of recomputed")

    monkeypatch.setattr("paper2tutorial.pipeline.load_paper", _should_not_be_called)
    resumed_sb = pipeline.plan_only(SAMPLE_PAPER)
    assert len(resumed_sb.scenes) == result.scene_count


def test_pipeline_text_only_mode_duration_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[list[AudioArtifact]] = []
    _install_fast_render_and_compose_mocks(monkeypatch, captured)

    cfg = PipelineConfig(
        language="en",
        narration_mode="text",
        work_dir=str(tmp_path / "work_text"),
        output_dir=str(tmp_path / "output_text"),
        cache_dir=str(tmp_path / "cache_text"),
        resume=False,
    )
    cfg.llm.provider = "mock"
    cfg.tts.provider = "silent"
    cfg.duration.target_sec = 210.0

    pipeline = Paper2TutorialPipeline(cfg)
    result = pipeline.run(SAMPLE_PAPER)

    assert result.language == "en"
    assert result.narration_mode == "text"
    assert 180.0 <= result.total_duration_sec <= 600.0
    assert len(captured) == 1
    assert all(not art.has_voice for art in captured[0])


def test_pipeline_rebalances_when_initial_audio_outside_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[list[AudioArtifact]] = []
    _install_fast_render_and_compose_mocks(monkeypatch, captured)

    cfg = PipelineConfig(
        language="en",
        narration_mode="text",
        work_dir=str(tmp_path / "work_rebal"),
        output_dir=str(tmp_path / "output_rebal"),
        cache_dir=str(tmp_path / "cache_rebal"),
        resume=False,
    )
    cfg.llm.provider = "mock"
    cfg.tts.provider = "silent"
    cfg.duration.target_sec = 240.0

    pipeline = Paper2TutorialPipeline(cfg)
    storyboard = pipeline.plan_only(SAMPLE_PAPER)

    call_count = {"synth": 0, "rebalance": 0}
    from paper2tutorial.planning import StoryboardPlanner
    from paper2tutorial.tts import synthesize_storyboard_audio as real_synth

    real_rebalance = StoryboardPlanner.rebalance_storyboard

    def _short_first_synth(sb: Storyboard, config: PipelineConfig, audio_dir: Path) -> list[AudioArtifact]:
        call_count["synth"] += 1
        artifacts = real_synth(sb, config, audio_dir)
        if call_count["synth"] == 1:
            # Artificially under-shoot to ~120s on pass 1 to force rebalance loop
            per_scene = round(120.0 / max(1, len(artifacts)), 3)
            return [art.model_copy(update={"duration_sec": per_scene}) for art in artifacts]
        return artifacts

    def _tracked_rebalance(self, sb: Storyboard, actual_durations: dict[str, float]):
        call_count["rebalance"] += 1
        return real_rebalance(self, sb, actual_durations)

    monkeypatch.setattr("paper2tutorial.pipeline.synthesize_storyboard_audio", _short_first_synth)
    monkeypatch.setattr(StoryboardPlanner, "rebalance_storyboard", _tracked_rebalance)

    result = pipeline.render_from_storyboard(storyboard)
    assert call_count["rebalance"] >= 1
    assert 180.0 <= result.total_duration_sec <= 600.0


@pytest.mark.slow
@pytest.mark.skipif(not HAS_MANIM_AND_FFMPEG, reason="manim and/or ffmpeg not installed")
def test_real_manim_ffmpeg_e2e_short(tmp_path: Path) -> None:
    """Real Manim + FFmpeg end-to-end test on a short 2-scene text-only storyboard."""
    cfg = PipelineConfig(
        language="en",
        narration_mode="text",
        work_dir=str(tmp_path / "work_real"),
        output_dir=str(tmp_path / "output_real"),
        cache_dir=str(tmp_path / "cache_real"),
        resume=False,
    )
    cfg.llm.provider = "mock"
    cfg.tts.provider = "silent"
    cfg.animation.mode = "template"
    cfg.animation.quality = "low"
    cfg.animation.fps = 15
    cfg.animation.max_workers = 1
    cfg.duration.allow_short_test = True
    cfg.duration.min_sec = 6.0
    cfg.duration.target_sec = 10.0
    cfg.duration.max_sec = 40.0

    from paper2tutorial.models import SceneSpec

    storyboard = Storyboard(
        paper_title="Attention Mini E2E",
        authors=["Test Author"],
        language="en",
        narration_mode="text",
        target_duration_sec=10.0,
        min_duration_sec=6.0,
        max_duration_sec=40.0,
        scenes=[
            SceneSpec(
                scene_id="scene_01",
                index=1,
                title="Scaled Dot-Product Attention",
                visual_type="title_card",
                narration_text=(
                    "Transformers replace sequential recurrence with parallel self-attention "
                    "across all sequence positions."
                ),
                on_screen_captions=[
                    "Transformers replace recurrence with parallel self-attention."
                ],
                key_points=["Parallel matrix operations", "Constant O(1) path length"],
                target_duration_sec=5.0,
            ),
            SceneSpec(
                scene_id="scene_02",
                index=2,
                title="Key Takeaways",
                visual_type="summary",
                narration_text=(
                    "Scaling dot products by square root of key dimension stabilizes gradients "
                    "and unlocks modern large language models."
                ),
                on_screen_captions=[
                    "Scaling by sqrt(d_k) stabilizes softmax gradients."
                ],
                key_points=["Stable softmax gradients", "Multi-head subspaces"],
                target_duration_sec=5.0,
            ),
        ],
    )

    pipeline = Paper2TutorialPipeline(cfg)
    result = pipeline.render_from_storyboard(storyboard)

    final_mp4 = Path(result.final_video_path)
    assert final_mp4.exists()
    info = probe_media(final_mp4)
    assert info.has_video is True
    assert info.has_audio is True
    assert 6.0 <= info.duration_sec <= 40.0
