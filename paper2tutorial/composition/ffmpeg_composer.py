"""FFmpeg-based scene muxing, loudness normalization, concatenation, BGM mixing, and subtitle burning."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from paper2tutorial.composition.probe import MediaInfo, probe_media
from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import CompositionError
from paper2tutorial.models import AudioArtifact, RenderedScene

logger = logging.getLogger(__name__)


def _escape_concat_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's concat demuxer list file."""
    return str(path.resolve()).replace("'", r"'\''")


def _escape_subtitles_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's libass subtitles filter argument."""
    raw = str(path.resolve())
    # Order matters: backslashes first, then colons, single quotes, and brackets.
    escaped = raw.replace("\\", r"\\")
    escaped = escaped.replace(":", r"\:")
    escaped = escaped.replace("'", r"\'")
    escaped = escaped.replace("[", r"\[")
    escaped = escaped.replace("]", r"\]")
    return escaped


class VideoComposer:
    """Composes rendered Manim scenes and audio artifacts into a broadcast-ready MP4."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    @staticmethod
    def _require_ffmpeg() -> str:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise CompositionError(
                "ffmpeg executable not found on PATH. Please install FFmpeg."
            )
        return ffmpeg_bin

    @staticmethod
    def _run_ffmpeg(cmd: list[str], context: str) -> None:
        logger.debug("Running FFmpeg (%s): %s", context, " ".join(cmd))
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise CompositionError(f"FFmpeg invocation failed during {context}: {exc}") from exc

        if proc.returncode != 0:
            stderr_tail = "\n".join((proc.stderr or "").strip().splitlines()[-15:])
            raise CompositionError(
                f"FFmpeg failed during {context} (exit {proc.returncode}):\n{stderr_tail}"
            )

    def mux_scene(
        self,
        video_path: Path,
        audio_artifact: AudioArtifact,
        output_path: Path,
    ) -> Path:
        """Mux a rendered scene video with its voiceover or a clean silent AAC track.

        - Normalizes video resolution, pixel format (yuv420p), and frame rate.
        - Pads short video clips via `tpad=stop_mode=clone` or trims long clips to match
          `audio_artifact.duration_sec` cleanly.
        - When `audio_artifact.has_voice` and `audio_artifact.audio_path` exist, encodes
          audio to 48 kHz stereo AAC with EBU R128 loudness normalization (`loudnorm`).
        - When `not audio_artifact.has_voice` (text-only / silent mode), generates a clean
          silent 48 kHz stereo AAC audio stream of exact `audio_artifact.duration_sec` so
          the MP4 plays cleanly across browsers, desktop players, and YouTube.

        Args:
            video_path: Path to the rendered Manim scene MP4.
            audio_artifact: Corresponding scene audio/timing artifact.
            output_path: Destination path for the muxed scene clip MP4.

        Returns:
            Path to the written scene clip MP4.
        """
        ffmpeg_bin = self._require_ffmpeg()
        src_video = Path(video_path)
        dst_clip = Path(output_path)

        if not src_video.exists():
            raise CompositionError(f"Rendered scene video not found: {src_video}")

        dst_clip.parent.mkdir(parents=True, exist_ok=True)

        video_info = probe_media(src_video)
        if not video_info.has_video:
            raise CompositionError(f"Scene file contains no video stream: {src_video}")

        target_dur = round(max(0.1, float(audio_artifact.duration_sec)), 3)
        width, height = self.config.animation.resolution()
        fps = self.config.animation.fps

        # Build video filter chain: normalize geometry/fps, pad if shorter, trim to exact duration.
        v_filters: list[str] = [
            f"scale={width}:{height}:force_original_aspect_ratio=decrease",
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black",
            f"fps={fps}",
        ]
        if video_info.duration_sec < target_dur - 0.02:
            stop_pad = round(target_dur - video_info.duration_sec + 0.15, 3)
            v_filters.append(f"tpad=stop_mode=clone:stop_duration={stop_pad:.3f}")
        v_filters.extend(
            [
                f"trim=duration={target_dur:.3f}",
                "setpts=PTS-STARTPTS",
                "format=yuv420p",
            ]
        )
        v_chain = ",".join(v_filters)

        has_valid_voice = (
            audio_artifact.has_voice
            and audio_artifact.audio_path is not None
            and Path(audio_artifact.audio_path).exists()
        )

        cmd: list[str] = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src_video),
        ]

        if has_valid_voice:
            audio_src = Path(audio_artifact.audio_path)  # type: ignore[arg-type]
            lufs = self.config.composition.audio_lufs
            cmd.extend(["-i", str(audio_src)])
            a_chain = (
                f"loudnorm=I={lufs:.1f}:TP=-1.5:LRA=11,"
                f"aresample=48000,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad=whole_dur={target_dur:.3f},"
                f"atrim=0:{target_dur:.3f},"
                f"asetpts=PTS-STARTPTS"
            )
            filter_complex = f"[0:v]{v_chain}[vout];[1:a]{a_chain}[aout]"
        else:
            # Silent / text-only mode: generate clean 48kHz stereo silence of exact duration.
            cmd.extend(
                [
                    "-f",
                    "lavfi",
                    "-t",
                    f"{target_dur:.3f}",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                ]
            )
            a_chain = (
                f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"atrim=0:{target_dur:.3f},"
                f"asetpts=PTS-STARTPTS"
            )
            filter_complex = f"[0:v]{v_chain}[vout];[1:a]{a_chain}[aout]"

        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-t",
                f"{target_dur:.3f}",
                "-movflags",
                "+faststart",
                str(dst_clip),
            ]
        )

        self._run_ffmpeg(cmd, context=f"mux_scene({audio_artifact.scene_id})")
        return dst_clip

    def compose(
        self,
        rendered_scenes: list[RenderedScene],
        audio_artifacts: list[AudioArtifact],
        subtitles_path: Optional[Path],
        output_video_path: Path,
        work_dir: Path,
    ) -> tuple[Path, MediaInfo]:
        """Mux all scenes, concatenate into a single MP4, apply optional BGM/subtitles, and probe.

        Args:
            rendered_scenes: Ordered list of rendered Manim scene videos.
            audio_artifacts: Audio/timing artifacts corresponding to each scene_id.
            subtitles_path: Optional path to the generated SRT file.
            output_video_path: Target path for the final composed MP4 video.
            work_dir: Working directory where intermediate `clips/` files are written.

        Returns:
            Tuple of `(output_video_path, media_info)` verified via `probe_media`.
        """
        ffmpeg_bin = self._require_ffmpeg()

        if not rendered_scenes:
            raise CompositionError("Cannot compose video: rendered_scenes list is empty.")

        work_path = Path(work_dir)
        clips_dir = work_path / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        final_out = Path(output_video_path)
        final_out.parent.mkdir(parents=True, exist_ok=True)

        audio_by_id = {artifact.scene_id: artifact for artifact in audio_artifacts}
        muxed_clips: list[Path] = []

        for idx, scene in enumerate(rendered_scenes):
            audio = audio_by_id.get(scene.scene_id)
            if audio is None:
                raise CompositionError(
                    f"Missing AudioArtifact for rendered scene '{scene.scene_id}'."
                )
            clip_path = clips_dir / f"clip_{idx:02d}.mp4"
            muxed = self.mux_scene(Path(scene.video_path), audio, clip_path)
            muxed_clips.append(muxed)

        concat_list_path = clips_dir / "concat_list.txt"
        concat_lines = [f"file '{_escape_concat_path(clip)}'" for clip in muxed_clips]
        concat_list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        bgm_path_str = self.config.composition.bgm_path
        use_bgm = bool(bgm_path_str)
        bgm_file: Optional[Path] = None
        if use_bgm and bgm_path_str:
            bgm_file = Path(bgm_path_str)
            if not bgm_file.exists():
                raise CompositionError(f"Configured background music file not found: {bgm_file}")

        burn_subs = (
            self.config.should_burn_subtitles()
            and subtitles_path is not None
            and Path(subtitles_path).exists()
            and Path(subtitles_path).stat().st_size > 0
        )

        needs_postprocess = use_bgm or burn_subs
        concat_target = (clips_dir / "concat_merged.mp4") if needs_postprocess else final_out

        concat_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(concat_target),
        ]
        self._run_ffmpeg(concat_cmd, context="concat_scenes")

        if needs_postprocess:
            self._apply_postprocessing(
                ffmpeg_bin=ffmpeg_bin,
                input_video=concat_target,
                output_video=final_out,
                bgm_file=bgm_file if use_bgm else None,
                subtitles_file=Path(subtitles_path) if (burn_subs and subtitles_path) else None,
            )

        media_info = probe_media(final_out)
        if not media_info.has_video or media_info.duration_sec <= 0.0:
            raise CompositionError(
                f"Composed output failed media verification: {final_out} ({media_info})"
            )

        return final_out, media_info

    def _apply_postprocessing(
        self,
        ffmpeg_bin: str,
        input_video: Path,
        output_video: Path,
        bgm_file: Optional[Path],
        subtitles_file: Optional[Path],
    ) -> None:
        """Apply optional background music mixing and/or hardcoded SRT subtitle burning."""
        cmd: list[str] = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_video),
        ]

        filter_parts: list[str] = []
        video_map = "0:v"
        audio_map = "0:a"

        if bgm_file is not None:
            cmd.extend(["-stream_loop", "-1", "-i", str(bgm_file)])
            bgm_db = self.config.composition.bgm_volume_db
            filter_parts.append(
                f"[1:a]volume={bgm_db:.1f}dB,aresample=48000,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo[bgm];"
                f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
            )
            audio_map = "[aout]"

        if subtitles_file is not None:
            escaped_srt = _escape_subtitles_filter_path(subtitles_file)
            style = (
                "FontName=DejaVu Sans,FontSize=20,PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=28"
            )
            filter_parts.append(f"[0:v]subtitles='{escaped_srt}':force_style='{style}'[vout]")
            video_map = "[vout]"

        if filter_parts:
            cmd.extend(["-filter_complex", ";".join(filter_parts)])

        cmd.extend(["-map", video_map, "-map", audio_map])

        if subtitles_file is not None:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    str(self.config.animation.fps),
                ]
            )
        else:
            cmd.extend(["-c:v", "copy"])

        if bgm_file is not None:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
        else:
            cmd.extend(["-c:a", "copy"])

        cmd.extend(["-movflags", "+faststart", str(output_video)])
        self._run_ffmpeg(cmd, context="postprocess_bgm_and_subtitles")
