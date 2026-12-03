"""Manim animation engine: themes, LaTeX helpers, templates, AST codegen, and renderer."""

from paper2tutorial.animation.codegen import ManimCodeGenerator, validate_manim_code
from paper2tutorial.animation.latex_utils import (
    has_latex_installed,
    latex_to_readable_text,
    sanitize_latex,
)
from paper2tutorial.animation.renderer import SceneRenderer
from paper2tutorial.animation.templates import generate_template_script
from paper2tutorial.animation.themes import THEMES, ThemePalette, get_theme

__all__ = [
    "ThemePalette",
    "THEMES",
    "get_theme",
    "sanitize_latex",
    "has_latex_installed",
    "latex_to_readable_text",
    "validate_manim_code",
    "ManimCodeGenerator",
    "generate_template_script",
    "SceneRenderer",
]
