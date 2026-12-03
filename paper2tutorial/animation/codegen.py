"""AST safety validator and LLM-backed Manim code generator with self-healing repair."""

from __future__ import annotations

import ast
import json
import re
from typing import TYPE_CHECKING, Optional

from paper2tutorial.animation.themes import get_theme
from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import UnsafeCodeError
from paper2tutorial.models import SceneSpec, WordTiming

if TYPE_CHECKING:
    from paper2tutorial.llm.base import BaseLLMProvider

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "ctypes",
        "importlib",
        "pathlib",
        "builtins",
        "pickle",
        "marshal",
        "pty",
        "signal",
        "tempfile",
        "glob",
        "webbrowser",
        "ftplib",
        "smtplib",
        "telnetlib",
        "multiprocessing",
        "threading",
        "io",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "system",
        "popen",
        "breakpoint",
        "input",
    }
)

FORBIDDEN_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "unlink",
        "rmdir",
        "rmtree",
        "spawn",
        "fork",
        "execv",
        "execve",
        "read_text",
        "write_text",
        "read_bytes",
        "write_bytes",
    }
)

FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__code__",
    }
)

_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)


def strip_markdown_fences(raw_code: str) -> str:
    """Remove surrounding Markdown fenced code blocks from LLM-generated Python."""
    text = (raw_code or "").strip()
    if not text:
        return ""
    match = _PYTHON_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    # Handle edge case where leading/trailing ``` appear without language tag
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _base_looks_like_scene(base: ast.expr) -> bool:
    """Check whether a class base AST node refers to a Manim Scene subclass."""
    if isinstance(base, ast.Name):
        return base.id.endswith("Scene")
    if isinstance(base, ast.Attribute):
        return base.attr.endswith("Scene")
    return False


def validate_manim_code(code: str) -> None:
    """Validate that generated Manim code is syntactically valid, safe, and defines ``TutorialScene``.

    Args:
        code: Raw Python source string intended for execution by Manim.

    Raises:
        UnsafeCodeError: If syntax is invalid, ``TutorialScene(Scene)`` is missing, or
            forbidden imports / calls / sandbox-escape attributes are detected.
    """
    if not code or not code.strip():
        raise UnsafeCodeError("Generated Manim code is empty.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCodeError(f"Syntax error in Manim code at line {exc.lineno}: {exc.msg}") from exc

    has_tutorial_scene = False

    for node in ast.walk(tree):
        # 1. Check imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    raise UnsafeCodeError(f"Forbidden import detected: '{alias.name}'")

        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    raise UnsafeCodeError(f"Forbidden import-from detected: '{node.module}'")

        # 2. Check function/method calls
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALL_NAMES:
                raise UnsafeCodeError(f"Forbidden function call detected: '{func.id}()'")
            if isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_ATTR_CALLS:
                raise UnsafeCodeError(f"Forbidden attribute call detected: '.{func.attr}()'")

        # 3. Check sandbox-escape dunder attributes
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDER_ATTRS:
                raise UnsafeCodeError(f"Forbidden attribute access detected: '{node.attr}'")

        # 4. Verify TutorialScene(Scene) exists
        elif isinstance(node, ast.ClassDef) and node.name == "TutorialScene":
            if any(_base_looks_like_scene(base) for base in node.bases):
                has_tutorial_scene = True

    if not has_tutorial_scene:
        raise UnsafeCodeError(
            "Manim script must define a Scene subclass named 'TutorialScene'."
        )


_CODEGEN_SYSTEM_PROMPT = """You are an expert 3Blue1Brown-style Manim Community Edition (v0.18+) animation engineer.
Write a single, clean, self-contained Python script defining `class TutorialScene(Scene):`.

STRICT RULES:
1. Return ONLY valid Python code (no prose outside code).
2. Define `class TutorialScene(Scene):` with `def construct(self):`.
3. NEVER import `os`, `sys`, `subprocess`, `shutil`, `socket`, `http`, `urllib`, `requests`, `httpx`, `ctypes`, `importlib`, or `pathlib`.
4. NEVER call `eval`, `exec`, `compile`, `__import__`, `open`, `system`, or `popen`.
5. You MAY import from `manim`, `numpy`, `math`, `json`, `paper2tutorial.animation.primitives`, and `paper2tutorial.animation.themes`.
6. Use `safe_math_mobject`, `wrapped_text`, `fit_to_box`, `build_node_box`, `build_header_bar`, and `CaptionOverlayManager` from `paper2tutorial.animation.primitives` to prevent overlapping text, LaTeX crashes, and off-screen clipping!
7. Keep ALL main visual objects strictly within `x in [-6.3, 6.3]` and `y in [content_bottom, 2.6]` where `content_bottom = -2.1` when `show_captions=True` else `-3.3`.
8. Synchronize total runtime accurately to `duration_sec` using `CaptionOverlayManager.play_synced(...)` and `CaptionOverlayManager.finish_to(duration_sec)`.
9. Make visuals genuinely sharp, educational, and animated (progressive reveals, arrows, pulses, highlights, clean spacing, zero overlaps).
"""


class ManimCodeGenerator:
    """Generates and repairs custom 3Blue1Brown-style Manim scripts via an LLM provider."""

    def __init__(self, llm: BaseLLMProvider, config: PipelineConfig) -> None:
        self.llm = llm
        self.config = config

    def generate_scene_code(
        self,
        scene: SceneSpec,
        duration_sec: float,
        show_captions: bool,
        caption_segments: Optional[list[WordTiming]] = None,
    ) -> str:
        """Generate and AST-validate a custom Manim script for ``scene``.

        Args:
            scene: Structured scene specification.
            duration_sec: Exact target runtime in seconds.
            show_captions: Whether the bottom on-screen caption banner is active.
            caption_segments: Synchronized caption timings for the scene.

        Returns:
            Validated Python source code defining ``TutorialScene(Scene)``.

        Raises:
            UnsafeCodeError: If the generated code fails AST safety validation.
        """
        palette = get_theme(self.config.animation.theme)
        segments_payload = [
            {
                "text": seg.text,
                "start_sec": round(float(seg.start_sec), 3),
                "end_sec": round(float(seg.end_sec), 3),
            }
            for seg in (caption_segments or [])
        ]

        scene_summary = {
            "scene_id": scene.scene_id,
            "index": scene.index,
            "title": scene.title,
            "visual_type": scene.visual_type,
            "key_points": scene.key_points,
            "equations": [eq.model_dump(mode="json") for eq in scene.equations],
            "diagram": scene.diagram.model_dump(mode="json") if scene.diagram else None,
            "metrics": [m.model_dump(mode="json") for m in scene.metrics],
            "visual_notes": scene.visual_notes,
            "narration_text": scene.narration_text[:600],
        }

        content_bottom = -2.1 if show_captions else -3.3
        user_prompt = (
            f"Generate a polished Manim CE script for the following AI paper tutorial scene.\n\n"
            f"- Theme: `{self.config.animation.theme}`\n"
            f"- Palette colors: `{json.dumps(palette.model_dump(mode='json'))}`\n"
            f"- Exact target duration: `{duration_sec:.2f}` seconds\n"
            f"- show_captions: `{show_captions}` (content_top=2.6, content_bottom={content_bottom})\n"
            f"- caption_segments: `{json.dumps(segments_payload, ensure_ascii=False)}`\n\n"
            f"Scene specification (JSON):\n"
            f"```json\n{json.dumps(scene_summary, indent=2, ensure_ascii=False)}\n```\n\n"
            f"Ensure `self.camera.background_color = '{palette.background}'`, use `CaptionOverlayManager` "
            f"with `enabled={show_captions}`, call `captions.finish_to({duration_sec:.2f})` at the end, "
            f"and make every text/diagram element fit cleanly inside the safe content box."
        )

        raw = self.llm.generate_text(
            prompt=user_prompt,
            system_prompt=_CODEGEN_SYSTEM_PROMPT,
            temperature=min(0.4, self.config.llm.temperature),
        )
        code = strip_markdown_fences(raw)
        validate_manim_code(code)
        return code

    def repair_scene_code(
        self,
        code: str,
        error_traceback: str,
        scene: SceneSpec,
        duration_sec: float,
    ) -> str:
        """Prompt the LLM with a Manim error traceback to produce a fixed, safe script.

        Args:
            code: Previously failing Python script.
            error_traceback: Stderr/traceback emitted by Manim or AST validation.
            scene: Original ``SceneSpec`` for context.
            duration_sec: Target duration in seconds.

        Returns:
            Repaired and AST-validated Python source code.

        Raises:
            UnsafeCodeError: If the repaired code still fails AST safety validation.
        """
        trimmed_tb = (error_traceback or "")[-2500:]
        user_prompt = (
            f"The Manim script below failed for scene `{scene.scene_id}` (`{scene.title}`, "
            f"visual_type=`{scene.visual_type}`, duration=`{duration_sec:.2f}s`).\n\n"
            f"### Error / Traceback\n"
            f"```\n{trimmed_tb}\n```\n\n"
            f"### Failing Code\n"
            f"```python\n{code}\n```\n\n"
            f"Fix the root cause cleanly while preserving the visual design, exact duration "
            f"(`{duration_sec:.2f}s`), `TutorialScene(Scene)` class name, and all safety rules. "
            f"Return ONLY the complete fixed Python script."
        )

        raw = self.llm.generate_text(
            prompt=user_prompt,
            system_prompt=_CODEGEN_SYSTEM_PROMPT,
            temperature=0.15,
        )
        repaired = strip_markdown_fences(raw)
        validate_manim_code(repaired)
        return repaired
