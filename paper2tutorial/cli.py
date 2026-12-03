"""Typer + Rich command-line interface for paper2Tutorial."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from paper2tutorial.composition.probe import check_system_tools
from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import Paper2TutorialError
from paper2tutorial.models import PipelineResult, Storyboard

app = typer.Typer(
    name="paper2tutorial",
    help=(
        "Convert AI research papers (PDF, arXiv, Markdown/TXT) into 3-10 minute "
        "Manim-animated explainer videos with voiceover or text-only narration."
    ),
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()

API_KEY_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("GEMINI_API_KEY", "Google Gemini (LLM & TTS)"),
    ("OPENAI_API_KEY", "OpenAI (LLM & TTS)"),
    ("ANTHROPIC_API_KEY", "Anthropic Claude (LLM)"),
    ("ELEVENLABS_API_KEY", "ElevenLabs (TTS)"),
)

PYTHON_PACKAGES: tuple[tuple[str, str, bool], ...] = (
    ("pydantic", "Core data contracts", True),
    ("yaml", "YAML config support (PyYAML)", True),
    ("fitz", "PDF ingestion (PyMuPDF)", True),
    ("edge_tts", "Free neural TTS (edge-tts)", False),
    ("manim", "Animation renderer (Manim CE)", True),
    ("google.genai", "Gemini SDK (optional)", False),
    ("openai", "OpenAI SDK (optional)", False),
    ("anthropic", "Anthropic SDK (optional)", False),
)


def _format_mmss(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _build_config(
    config_path: Optional[Path] = None,
    *,
    lang: Optional[str] = None,
    narration_mode: Optional[str] = None,
    text_only: bool = False,
    duration: Optional[float] = None,
    min_duration: Optional[float] = None,
    max_duration: Optional[float] = None,
    llm: Optional[str] = None,
    tts: Optional[str] = None,
    mode: Optional[str] = None,
    theme: Optional[str] = None,
    quality: Optional[str] = None,
    work_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    resume: Optional[bool] = None,
) -> PipelineConfig:
    """Load base YAML/default config and apply CLI overrides with full Pydantic validation."""
    if config_path is not None:
        if not config_path.exists():
            raise typer.BadParameter(f"Config file not found: {config_path}")
        base = PipelineConfig.from_yaml(config_path)
    else:
        base = PipelineConfig()

    data: dict[str, Any] = base.model_dump(mode="python")

    if lang is not None:
        data["language"] = lang

    effective_narration_mode = "text" if text_only else narration_mode
    if effective_narration_mode is not None:
        data["narration_mode"] = effective_narration_mode

    if llm is not None:
        data["llm"]["provider"] = llm

    if tts is not None:
        data["tts"]["provider"] = tts
    elif data["narration_mode"] == "text":
        data["tts"]["provider"] = "silent"

    if min_duration is not None:
        data["duration"]["min_sec"] = min_duration
    if max_duration is not None:
        data["duration"]["max_sec"] = max_duration
    if duration is not None:
        data["duration"]["target_sec"] = duration

    if mode is not None:
        data["animation"]["mode"] = mode
    if theme is not None:
        data["animation"]["theme"] = theme
    if quality is not None:
        data["animation"]["quality"] = quality

    if work_dir is not None:
        data["work_dir"] = str(work_dir)
    if output_dir is not None:
        data["output_dir"] = str(output_dir)
    if resume is not None:
        data["resume"] = resume

    return PipelineConfig.model_validate(data)


def _render_config_panel(config: PipelineConfig, source_label: str) -> None:
    """Display an overview panel of active pipeline settings."""
    info_lines = [
        f"[bold]Source:[/bold] {source_label}",
        f"[bold]Language:[/bold] {config.language}   "
        f"[bold]Narration Mode:[/bold] {config.narration_mode}   "
        f"[bold]Resume:[/bold] {config.resume}",
        f"[bold]LLM:[/bold] {config.llm.provider} ({config.llm.resolved_model()})   "
        f"[bold]TTS:[/bold] {config.tts.provider}",
        f"[bold]Duration Budget:[/bold] target {_format_mmss(config.duration.target_sec)} "
        f"[{_format_mmss(config.duration.min_sec)} - {_format_mmss(config.duration.max_sec)}]",
        f"[bold]Animation:[/bold] {config.animation.mode} | theme={config.animation.theme} | "
        f"quality={config.animation.quality} ({config.animation.resolution()[0]}x"
        f"{config.animation.resolution()[1]}@{config.animation.fps}fps)",
        f"[bold]Directories:[/bold] work={config.work_dir} | output={config.output_dir}",
    ]
    console.print(
        Panel(
            "\n".join(info_lines),
            title="[bold cyan]paper2Tutorial Run Configuration[/bold cyan]",
            border_style="cyan",
        )
    )


def _render_storyboard_table(storyboard: Storyboard) -> None:
    """Print a formatted Rich table summarizing planned storyboard scenes."""
    table = Table(
        title=f"Storyboard: {storyboard.paper_title} ({len(storyboard.scenes)} scenes)",
        show_lines=False,
    )
    table.add_column("#", justify="right", style="cyan", width=4)
    table.add_column("Scene ID", style="magenta")
    table.add_column("Visual Type", style="green")
    table.add_column("Title", style="bold")
    table.add_column("Target", justify="right", style="yellow")
    table.add_column("Words", justify="right")

    for scene in storyboard.scenes:
        table.add_row(
            str(scene.index),
            scene.scene_id,
            scene.visual_type,
            scene.title,
            f"{scene.target_duration_sec:.1f}s",
            str(scene.word_count),
        )

    console.print(table)
    console.print(
        f"[bold]Total Target Duration:[/bold] {storyboard.total_target_duration_sec:.1f}s "
        f"({_format_mmss(storyboard.total_target_duration_sec)}) | "
        f"[bold]Total Words:[/bold] {storyboard.total_word_count} | "
        f"[bold]Narration Mode:[/bold] {storyboard.narration_mode}"
    )


def _render_result_summary(result: PipelineResult) -> None:
    """Display final rendered video metadata and per-scene diagnostics."""
    table = Table(title="Rendered Scenes", show_lines=False)
    table.add_column("Scene ID", style="magenta")
    table.add_column("Duration", justify="right", style="yellow")
    table.add_column("Fallback", justify="center")
    table.add_column("Retries", justify="right")
    table.add_column("Cache Hit", justify="center")

    for scene in result.scenes:
        table.add_row(
            scene.scene_id,
            f"{scene.duration_sec:.1f}s",
            "[yellow]yes[/yellow]" if scene.used_fallback else "[green]no[/green]",
            str(scene.retry_count),
            "[cyan]yes[/cyan]" if scene.cache_hit else "no",
        )

    console.print(table)
    summary_lines = [
        f"[bold green]Final Video:[/bold green] {result.final_video_path}",
        f"[bold]Subtitles:[/bold] {result.subtitles_path or 'None'}",
        f"[bold]Manifest:[/bold] {result.manifest_path}",
        f"[bold]Total Duration:[/bold] {result.total_duration_sec:.1f}s "
        f"({_format_mmss(result.total_duration_sec)})",
        f"[bold]Language:[/bold] {result.language} | "
        f"[bold]Narration Mode:[/bold] {result.narration_mode} | "
        f"[bold]Scenes:[/bold] {result.scene_count}",
    ]
    console.print(
        Panel(
            "\n".join(summary_lines),
            title="[bold green]paper2Tutorial Completed[/bold green]",
            border_style="green",
        )
    )


def _cli_progress(stage: str, message: str) -> None:
    console.print(f"  [bold cyan][{stage.upper()}][/bold cyan] {message}")


def _starter_config_yaml() -> str:
    """Return a clean, commented starter YAML configuration."""
    return (
        "# paper2Tutorial starter configuration\n"
        "# Run `paper2tutorial run examples/attention_mini_paper.md -c paper2tutorial.yaml`\n\n"
        + PipelineConfig().to_yaml_str()
    )


@app.command("run")
def run_cmd(
    source: str = typer.Argument(
        ...,
        help="Path to a PDF/Markdown/TXT paper, arXiv ID (e.g. 1706.03762), or arXiv URL.",
    ),
    config_file: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to YAML configuration file."
    ),
    lang: Optional[str] = typer.Option(
        None, "--lang", help="Narration/text language: 'tr' or 'en'."
    ),
    narration_mode: Optional[str] = typer.Option(
        None,
        "--narration-mode",
        help="Narration mode: 'voice', 'text' (silent captions), or 'voice_and_text'.",
    ),
    text_only: bool = typer.Option(
        False,
        "--text-only",
        help="Convenience flag setting narration_mode='text' (silent animated on-screen text).",
    ),
    duration: Optional[float] = typer.Option(
        None, "--duration", help="Target total duration in seconds (180-600)."
    ),
    min_duration: Optional[float] = typer.Option(
        None, "--min-duration", help="Minimum total duration in seconds (>= 180)."
    ),
    max_duration: Optional[float] = typer.Option(
        None, "--max-duration", help="Maximum total duration in seconds (<= 600)."
    ),
    llm: Optional[str] = typer.Option(
        None, "--llm", help="LLM provider: 'gemini', 'openai', 'anthropic', or 'mock'."
    ),
    tts: Optional[str] = typer.Option(
        None,
        "--tts",
        help="TTS provider: 'edge', 'gemini', 'openai', 'elevenlabs', or 'silent'.",
    ),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Animation render mode: 'hybrid' or 'template'."
    ),
    theme: Optional[str] = typer.Option(
        None,
        "--theme",
        help="Visual theme: '3b1b_dark', 'academic_light', or 'midnight_neon'.",
    ),
    quality: Optional[str] = typer.Option(
        None, "--quality", help="Render quality preset: 'low' (480p), 'medium' (720p), 'high' (1080p)."
    ),
    work_dir: Optional[Path] = typer.Option(
        None, "--work-dir", help="Working directory for resumable checkpoints and artifacts."
    ),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", help="Directory for final composed MP4 output."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Explicit output path for the final MP4 video."
    ),
    resume: Optional[bool] = typer.Option(
        None,
        "--resume/--no-resume",
        help="Resume from saved JSON checkpoints in work_dir when available.",
    ),
) -> None:
    """Run the full paper-to-tutorial-video pipeline end to end."""
    try:
        cfg = _build_config(
            config_file,
            lang=lang,
            narration_mode=narration_mode,
            text_only=text_only,
            duration=duration,
            min_duration=min_duration,
            max_duration=max_duration,
            llm=llm,
            tts=tts,
            mode=mode,
            theme=theme,
            quality=quality,
            work_dir=work_dir,
            output_dir=output_dir,
            resume=resume,
        )
    except (ValidationError, typer.BadParameter) as exc:
        console.print(Panel(str(exc), title="[bold red]Configuration Error[/bold red]", border_style="red"))
        raise typer.Exit(code=1) from exc

    _render_config_panel(cfg, source)

    from paper2tutorial.pipeline import Paper2TutorialPipeline

    try:
        pipeline = Paper2TutorialPipeline(cfg, progress_callback=_cli_progress)
        result = pipeline.run(source, output_video_path=output)
    except Paper2TutorialError as exc:
        console.print(Panel(str(exc), title="[bold red]Pipeline Error[/bold red]", border_style="red"))
        raise typer.Exit(code=1) from exc

    _render_result_summary(result)


@app.command("plan-only")
def plan_only_cmd(
    source: str = typer.Argument(
        ...,
        help="Path to a PDF/Markdown/TXT paper, arXiv ID, or arXiv URL.",
    ),
    config_file: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to YAML configuration file."
    ),
    lang: Optional[str] = typer.Option(
        None, "--lang", help="Narration/text language: 'tr' or 'en'."
    ),
    narration_mode: Optional[str] = typer.Option(
        None,
        "--narration-mode",
        help="Narration mode: 'voice', 'text', or 'voice_and_text'.",
    ),
    text_only: bool = typer.Option(
        False,
        "--text-only",
        help="Convenience flag setting narration_mode='text'.",
    ),
    duration: Optional[float] = typer.Option(
        None, "--duration", help="Target total duration in seconds (180-600)."
    ),
    min_duration: Optional[float] = typer.Option(
        None, "--min-duration", help="Minimum total duration in seconds (>= 180)."
    ),
    max_duration: Optional[float] = typer.Option(
        None, "--max-duration", help="Maximum total duration in seconds (<= 600)."
    ),
    llm: Optional[str] = typer.Option(
        None, "--llm", help="LLM provider: 'gemini', 'openai', 'anthropic', or 'mock'."
    ),
    work_dir: Optional[Path] = typer.Option(
        None, "--work-dir", help="Working directory for checkpoints."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Path to write editable storyboard JSON."
    ),
    resume: Optional[bool] = typer.Option(
        None,
        "--resume/--no-resume",
        help="Resume from saved JSON checkpoints when available.",
    ),
) -> None:
    """Ingest, analyze, and generate an editable storyboard.json without rendering video."""
    try:
        cfg = _build_config(
            config_file,
            lang=lang,
            narration_mode=narration_mode,
            text_only=text_only,
            duration=duration,
            min_duration=min_duration,
            max_duration=max_duration,
            llm=llm,
            work_dir=work_dir,
            resume=resume,
        )
    except (ValidationError, typer.BadParameter) as exc:
        console.print(Panel(str(exc), title="[bold red]Configuration Error[/bold red]", border_style="red"))
        raise typer.Exit(code=1) from exc

    _render_config_panel(cfg, source)

    from paper2tutorial.pipeline import Paper2TutorialPipeline

    try:
        pipeline = Paper2TutorialPipeline(cfg, progress_callback=_cli_progress)
        storyboard = pipeline.plan_only(source, storyboard_out=output)
    except Paper2TutorialError as exc:
        console.print(Panel(str(exc), title="[bold red]Planning Error[/bold red]", border_style="red"))
        raise typer.Exit(code=1) from exc

    sb_dest = output if output is not None else (Path(cfg.work_dir) / "storyboard.json")
    _render_storyboard_table(storyboard)
    console.print(
        Panel(
            f"Storyboard saved to [bold green]{sb_dest}[/bold green]\n"
            f"Edit it as desired, then run:\n"
            f"  [cyan]paper2tutorial render-storyboard {sb_dest}[/cyan]",
            title="[bold green]Planning Complete[/bold green]",
            border_style="green",
        )
    )


@app.command("render-storyboard")
def render_storyboard_cmd(
    storyboard_json: Path = typer.Argument(
        ...,
        help="Path to an existing or edited storyboard.json file.",
    ),
    config_file: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to YAML configuration file."
    ),
    narration_mode: Optional[str] = typer.Option(
        None,
        "--narration-mode",
        help="Override narration mode ('voice', 'text', or 'voice_and_text').",
    ),
    text_only: bool = typer.Option(
        False,
        "--text-only",
        help="Convenience flag setting narration_mode='text'.",
    ),
    llm: Optional[str] = typer.Option(
        None, "--llm", help="LLM provider for hybrid Manim generation or rebalancing."
    ),
    tts: Optional[str] = typer.Option(
        None, "--tts", help="TTS provider: 'edge', 'gemini', 'openai', 'elevenlabs', or 'silent'."
    ),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Animation render mode: 'hybrid' or 'template'."
    ),
    theme: Optional[str] = typer.Option(
        None, "--theme", help="Visual theme: '3b1b_dark', 'academic_light', or 'midnight_neon'."
    ),
    quality: Optional[str] = typer.Option(
        None, "--quality", help="Render quality preset: 'low', 'medium', or 'high'."
    ),
    work_dir: Optional[Path] = typer.Option(
        None, "--work-dir", help="Working directory for intermediate artifacts."
    ),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", help="Directory for final composed MP4 output."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Explicit output path for the final MP4 video."
    ),
    resume: Optional[bool] = typer.Option(
        None, "--resume/--no-resume", help="Reuse cached artifacts when available."
    ),
) -> None:
    """Render a tutorial video from an existing or hand-edited storyboard.json."""
    if not storyboard_json.exists():
        console.print(
            Panel(
                f"Storyboard file not found: {storyboard_json}",
                title="[bold red]File Not Found[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    try:
        storyboard = Storyboard.model_validate_json(storyboard_json.read_text(encoding="utf-8"))
    except (ValidationError, OSError) as exc:
        console.print(
            Panel(
                f"Failed to load storyboard JSON: {exc}",
                title="[bold red]Invalid Storyboard[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from exc

    effective_mode = "text" if text_only else (narration_mode or storyboard.narration_mode)
    try:
        cfg = _build_config(
            config_file,
            lang=storyboard.language,
            narration_mode=effective_mode,
            llm=llm,
            tts=tts,
            mode=mode,
            theme=theme,
            quality=quality,
            work_dir=work_dir,
            output_dir=output_dir,
            resume=resume,
        )
    except (ValidationError, typer.BadParameter) as exc:
        console.print(Panel(str(exc), title="[bold red]Configuration Error[/bold red]", border_style="red"))
        raise typer.Exit(code=1) from exc

    storyboard = storyboard.model_copy(update={"narration_mode": cfg.narration_mode})
    _render_config_panel(cfg, str(storyboard_json))

    from paper2tutorial.pipeline import Paper2TutorialPipeline

    try:
        pipeline = Paper2TutorialPipeline(cfg, progress_callback=_cli_progress)
        result = pipeline.render_from_storyboard(storyboard, output_video_path=output)
    except Paper2TutorialError as exc:
        console.print(Panel(str(exc), title="[bold red]Render Error[/bold red]", border_style="red"))
        raise typer.Exit(code=1) from exc

    _render_result_summary(result)


@app.command("init-config")
def init_config_cmd(
    output: Path = typer.Option(
        Path("paper2tutorial.yaml"),
        "--output",
        "-o",
        help="Destination path for the starter YAML config.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite the file if it already exists.",
    ),
) -> None:
    """Write a starter paper2tutorial.yaml configuration file."""
    if output.exists() and not force:
        console.print(
            Panel(
                f"Config file already exists: [bold]{output}[/bold]\n"
                f"Pass [cyan]--force[/cyan] to overwrite it.",
                title="[bold yellow]Already Exists[/bold yellow]",
                border_style="yellow",
            )
        )
        raise typer.Exit(code=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_starter_config_yaml(), encoding="utf-8")
    console.print(
        Panel(
            f"Starter configuration written to [bold green]{output}[/bold green].\n"
            f"Edit it to customize language, narration_mode (voice / text / voice_and_text), "
            f"LLM/TTS providers, and Manim theme.",
            title="[bold green]Config Initialized[/bold green]",
            border_style="green",
        )
    )


@app.command("doctor")
def doctor_cmd() -> None:
    """Verify system tools (ffmpeg, ffprobe, manim, LaTeX) and configured API keys."""
    tools = check_system_tools()

    tools_table = Table(title="System Tools", show_lines=False)
    tools_table.add_column("Tool", style="bold cyan")
    tools_table.add_column("Status", justify="center")
    tools_table.add_column("Path / Notes")

    tool_notes = {
        "ffmpeg": "Required for video/audio composition",
        "ffprobe": "Required for duration & stream verification",
        "manim": "Required for rendering Manim animations",
        "pdflatex": "Optional (needed for LaTeX MathTex equations; Text fallback used if missing)",
        "dvisvgm": "Optional (paired with pdflatex for Manim MathTex)",
    }

    missing_required: list[str] = []
    for name, resolved in tools.items():
        if resolved:
            tools_table.add_row(name, "[bold green]OK[/bold green]", resolved)
        else:
            is_req = name in ("ffmpeg", "ffprobe", "manim")
            status = "[bold red]MISSING[/bold red]" if is_req else "[yellow]OPTIONAL[/yellow]"
            if is_req:
                missing_required.append(name)
            tools_table.add_row(name, status, tool_notes.get(name, ""))

    console.print(tools_table)

    env_table = Table(title="LLM & TTS API Keys", show_lines=False)
    env_table.add_column("Env Variable", style="bold magenta")
    env_table.add_column("Status", justify="center")
    env_table.add_column("Provider")

    any_llm_key = False
    for var_name, desc in API_KEY_ENV_VARS:
        is_set = bool(os.environ.get(var_name))
        if is_set and var_name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            any_llm_key = True
        status = "[bold green]SET[/bold green]" if is_set else "[dim]not set[/dim]"
        env_table.add_row(var_name, status, desc)

    console.print(env_table)

    pkg_table = Table(title="Python Packages", show_lines=False)
    pkg_table.add_column("Package", style="bold")
    pkg_table.add_column("Status", justify="center")
    pkg_table.add_column("Role")

    for mod_name, role, required in PYTHON_PACKAGES:
        found = importlib.util.find_spec(mod_name) is not None
        if found:
            status = "[green]installed[/green]"
        elif required:
            status = "[red]missing[/red]"
        else:
            status = "[dim]optional[/dim]"
        pkg_table.add_row(mod_name, status, role)

    console.print(pkg_table)

    hints: list[str] = []
    if missing_required:
        hints.append(
            f"[red]Missing required system tool(s):[/red] {', '.join(missing_required)}"
        )
    else:
        hints.append("[green]All core media & animation tools are installed![/green]")

    if not any_llm_key:
        hints.append(
            "[yellow]No LLM API key detected.[/yellow] Set GEMINI_API_KEY / OPENAI_API_KEY / "
            "ANTHROPIC_API_KEY, or test offline with [cyan]--llm mock --text-only[/cyan]."
        )
    else:
        hints.append("[green]LLM API credentials detected.[/green]")

    console.print(Panel("\n".join(hints), title="[bold]Environment Readiness[/bold]", border_style="cyan"))


if __name__ == "__main__":
    app()
