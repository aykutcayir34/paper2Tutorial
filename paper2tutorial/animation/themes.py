"""Visual color palettes and typography themes for Manim tutorial scenes."""

from __future__ import annotations

from pydantic import BaseModel, Field

from paper2tutorial.models import ThemeName


class ThemePalette(BaseModel):
    """Color and typography palette for a Manim animation theme."""

    background: str = Field(..., description="Canvas background hex color.")
    surface: str = Field(..., description="Card / node fill hex color.")
    primary: str = Field(..., description="Primary brand / node accent hex color.")
    secondary: str = Field(..., description="Secondary accent hex color.")
    accent: str = Field(..., description="Warm / high-contrast focal accent hex color.")
    text: str = Field(..., description="Primary readable text hex color.")
    muted_text: str = Field(..., description="Secondary / sublabel text hex color.")
    math_color: str = Field(..., description="Equation / MathTex foreground hex color.")
    highlight: str = Field(..., description="Active spotlight / pulse highlight hex color.")
    success: str = Field(..., description="Positive / benchmark-winner hex color.")
    caption_bg: str = Field(..., description="Bottom caption banner background hex color.")
    caption_text: str = Field(..., description="Bottom caption banner text hex color.")
    font_name: str = Field(default="DejaVu Sans", description="Pango-compatible sans-serif font.")

    def category_color(self, category: str) -> str:
        """Map an architecture/flowchart node category to a harmonious palette color."""
        mapping = {
            "input": self.primary,
            "process": self.secondary,
            "model": self.accent,
            "math": self.highlight,
            "output": self.success,
            "decision": self.accent,
        }
        return mapping.get(category, self.primary)


THEMES: dict[ThemeName, ThemePalette] = {
    "3b1b_dark": ThemePalette(
        background="#0F172A",
        surface="#1E293B",
        primary="#38BDF8",
        secondary="#A78BFA",
        accent="#F59E0B",
        text="#F8FAFC",
        muted_text="#94A3B8",
        math_color="#E0F2FE",
        highlight="#FBBF24",
        success="#34D399",
        caption_bg="#020617",
        caption_text="#F8FAFC",
        font_name="DejaVu Sans",
    ),
    "academic_light": ThemePalette(
        background="#F8FAFC",
        surface="#FFFFFF",
        primary="#1E3A8A",
        secondary="#0D9488",
        accent="#BE123C",
        text="#0F172A",
        muted_text="#475569",
        math_color="#1E293B",
        highlight="#D97706",
        success="#059669",
        caption_bg="#0F172A",
        caption_text="#F8FAFC",
        font_name="DejaVu Sans",
    ),
    "midnight_neon": ThemePalette(
        background="#09090B",
        surface="#18181B",
        primary="#22D3EE",
        secondary="#E879F9",
        accent="#A3E635",
        text="#FAFAFA",
        muted_text="#A1A1AA",
        math_color="#67E8F9",
        highlight="#FDE047",
        success="#4ADE80",
        caption_bg="#09090B",
        caption_text="#FAFAFA",
        font_name="DejaVu Sans",
    ),
}


def get_theme(name: ThemeName) -> ThemePalette:
    """Return the ThemePalette registered under ``name``.

    Raises:
        ValueError: If ``name`` is not a recognized theme identifier.
    """
    if name not in THEMES:
        available = ", ".join(sorted(THEMES.keys()))
        raise ValueError(f"Unknown theme '{name}'. Available themes: {available}")
    return THEMES[name]
