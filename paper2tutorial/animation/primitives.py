"""Reusable 3Blue1Brown-style Manim primitives and synchronized caption manager.

All Manim imports are resolved lazily inside functions/methods so this module can be
safely imported and unit-tested even in environments without Manim installed, while
executing natively inside Manim rendering subprocesses.
"""

from __future__ import annotations

import textwrap
from typing import Any, Optional

from paper2tutorial.animation.latex_utils import (
    has_latex_installed,
    latex_to_readable_text,
    sanitize_latex,
)
from paper2tutorial.animation.themes import ThemePalette


def wrap_text_str(text: str, max_chars: int = 58, max_lines: Optional[int] = None) -> str:
    """Wrap multi-paragraph Turkish/English text cleanly without overflowing bounds."""
    cleaned = (text or "").strip()
    if not cleaned:
        return " "

    paragraphs = cleaned.splitlines()
    wrapped_lines: list[str] = []
    for para in paragraphs:
        para_stripped = para.strip()
        if not para_stripped:
            continue
        filled = textwrap.fill(
            para_stripped,
            width=max(10, max_chars),
            break_long_words=False,
            break_on_hyphens=False,
        )
        wrapped_lines.extend(filled.splitlines())

    if not wrapped_lines:
        return " "

    if max_lines is not None and len(wrapped_lines) > max_lines:
        kept = wrapped_lines[:max_lines]
        last = kept[-1].rstrip(" .,;:")
        if len(last) >= max_chars:
            last = last[: max(1, max_chars - 1)].rstrip()
        kept[-1] = f"{last}…"
        wrapped_lines = kept

    return "\n".join(wrapped_lines)


def fit_to_box(mobject: Any, max_width: float, max_height: float) -> Any:
    """Scale down ``mobject`` proportionally ONLY if it exceeds ``(max_width, max_height)``.

    Never scales up small elements, preserving typographic hierarchy while preventing
    off-screen clipping or element overlap.
    """
    if mobject is None:
        return mobject
    width = float(getattr(mobject, "width", 0.0) or 0.0)
    height = float(getattr(mobject, "height", 0.0) or 0.0)
    if width <= 0.0 or height <= 0.0:
        return mobject

    scale_x = max_width / width if max_width > 0 and width > max_width else 1.0
    scale_y = max_height / height if max_height > 0 and height > max_height else 1.0
    factor = min(scale_x, scale_y)
    if factor < 1.0:
        mobject.scale(factor)
    return mobject


def wrapped_text(
    text: str,
    max_chars: int = 58,
    font_size: int = 24,
    color: str = "#F8FAFC",
    line_spacing: float = 0.85,
    font_name: str = "DejaVu Sans",
    weight: str = "NORMAL",
    max_lines: Optional[int] = None,
) -> Any:
    """Create a Manim ``Text`` mobject wrapped cleanly for 16:9 frames."""
    from manim import Text

    formatted = wrap_text_str(text, max_chars=max_chars, max_lines=max_lines)
    return Text(
        formatted,
        font_size=font_size,
        color=color,
        line_spacing=line_spacing,
        font=font_name,
        weight=weight,
    )


def safe_math_mobject(
    latex_str: str,
    plain_text: str = "",
    color: str = "#E0F2FE",
    font_size: int = 42,
    font_name: str = "DejaVu Sans",
) -> Any:
    """Build a ``MathTex`` mobject with automatic fallback to styled ``Text``.

    Attempts ``MathTex(sanitize_latex(latex_str))`` inside a try/except block whenever
    LaTeX is installed. If compilation fails (or LaTeX is missing), falls back cleanly
    to readable Unicode ``Text`` so a scene render never crashes on a bad formula.
    """
    from manim import MathTex, Text

    sanitized = sanitize_latex(latex_str)
    if sanitized and has_latex_installed():
        try:
            mob = MathTex(sanitized, font_size=font_size, color=color)
            return fit_to_box(mob, max_width=12.6, max_height=2.4)
        except Exception:
            pass

    fallback = (plain_text or "").strip() or latex_to_readable_text(latex_str) or "..."
    formatted = wrap_text_str(fallback, max_chars=48, max_lines=3)
    fallback_size = max(18, int(round(font_size * 0.65)))
    mob = Text(
        formatted,
        font_size=fallback_size,
        color=color,
        font=font_name,
        line_spacing=0.9,
    )
    return fit_to_box(mob, max_width=12.6, max_height=2.4)


def build_node_box(
    label: str,
    sublabel: str = "",
    fill_color: str = "#1E293B",
    stroke_color: str = "#38BDF8",
    text_color: str = "#F8FAFC",
    width: float = 2.6,
    height: float = 1.05,
    sublabel_color: Optional[str] = None,
    font_name: str = "DejaVu Sans",
    corner_radius: float = 0.14,
) -> Any:
    """Create a sleek ``RoundedRectangle`` node with centered wrapped title and sublabel."""
    from manim import DOWN, RoundedRectangle, VGroup

    box = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=corner_radius,
        fill_color=fill_color,
        fill_opacity=0.94,
        stroke_color=stroke_color,
        stroke_width=2.5,
    )

    max_label_chars = max(12, int(width * 8.5))
    title_mob = wrapped_text(
        label or "Step",
        max_chars=max_label_chars,
        font_size=22,
        color=text_color,
        line_spacing=0.82,
        font_name=font_name,
        weight="BOLD",
        max_lines=2,
    )

    if sublabel and sublabel.strip():
        sub_mob = wrapped_text(
            sublabel.strip(),
            max_chars=max(14, int(width * 10.5)),
            font_size=15,
            color=sublabel_color or text_color,
            line_spacing=0.80,
            font_name=font_name,
            max_lines=2,
        )
        if not sublabel_color:
            sub_mob.set_opacity(0.75)
        text_group = VGroup(title_mob, sub_mob).arrange(DOWN, buff=0.09)
    else:
        text_group = VGroup(title_mob)

    fit_to_box(text_group, max_width=max(0.4, width - 0.28), max_height=max(0.3, height - 0.20))
    text_group.move_to(box.get_center())
    return VGroup(box, text_group)


def build_header_bar(
    title: str,
    scene_index: int,
    palette: ThemePalette,
    badge_text: str = "",
) -> Any:
    """Build a crisp top header bar occupying ``y in [2.85, 3.72]`` (never colliding with content)."""
    from manim import DOWN, LEFT, RIGHT, UP, Line, RoundedRectangle, VGroup

    label = badge_text or f"{scene_index + 1:02d}"
    badge_txt = wrapped_text(
        label,
        max_chars=12,
        font_size=16,
        color=palette.background,
        font_name=palette.font_name,
        weight="BOLD",
        max_lines=1,
    )
    badge_bg = RoundedRectangle(
        width=max(0.62, badge_txt.width + 0.28),
        height=0.40,
        corner_radius=0.10,
        fill_color=palette.primary,
        fill_opacity=1.0,
        stroke_width=0,
    )
    badge_txt.move_to(badge_bg.get_center())
    badge = VGroup(badge_bg, badge_txt)

    title_mob = wrapped_text(
        title or "Tutorial Scene",
        max_chars=52,
        font_size=30,
        color=palette.text,
        font_name=palette.font_name,
        weight="BOLD",
        max_lines=1,
    )
    fit_to_box(title_mob, max_width=11.4, max_height=0.52)

    top_row = VGroup(badge, title_mob).arrange(RIGHT, buff=0.25)
    top_row.to_edge(UP, buff=0.28)
    top_row.to_edge(LEFT, buff=0.55)

    divider = Line(
        start=LEFT * 6.55,
        end=RIGHT * 6.55,
        stroke_color=palette.primary,
        stroke_width=1.6,
        stroke_opacity=0.45,
    )
    divider.next_to(top_row, DOWN, buff=0.14)
    divider.set_x(0.0)
    return VGroup(top_row, divider)


class CaptionOverlayManager:
    """Manages a sleek bottom caption banner synchronized with scene playback timing.

    Reserves ``y in [-3.8, -2.5]`` (centered at ``DOWN * 3.15``) when ``enabled=True``.
    Tracks cumulative elapsed animation time so both captions and total scene duration
    stay accurately synchronized to ``target_duration_sec``.
    """

    def __init__(
        self,
        scene: Any,
        caption_segments: list[dict[str, Any]],
        bg_color: str = "#020617",
        text_color: str = "#F8FAFC",
        accent_color: str = "#38BDF8",
        font_name: str = "DejaVu Sans",
        enabled: bool = True,
    ) -> None:
        self.scene = scene
        self.enabled = bool(enabled)
        self.bg_color = bg_color
        self.text_color = text_color
        self.accent_color = accent_color
        self.font_name = font_name
        self.segments = self._normalize_segments(caption_segments)
        self.elapsed: float = 0.0
        self._bar: Any = None
        self._current_text_mob: Any = None
        self._current_segment_idx: int = -1
        self._initialized: bool = False

    @staticmethod
    def _normalize_segments(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize and sort caption segment dicts by start time."""
        normalized: list[dict[str, Any]] = []
        for seg in raw_segments or []:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            start_sec = max(0.0, float(seg.get("start_sec", 0.0)))
            end_sec = max(start_sec + 0.1, float(seg.get("end_sec", start_sec + 2.0)))
            normalized.append({"text": text, "start_sec": start_sec, "end_sec": end_sec})
        normalized.sort(key=lambda item: item["start_sec"])
        return normalized

    def _segment_index_at(self, t: float) -> int:
        """Find the active caption segment index at timestamp ``t``."""
        if not self.segments:
            return -1
        for idx, seg in enumerate(self.segments):
            if seg["start_sec"] - 1e-3 <= t < seg["end_sec"]:
                return idx
        # Between segments or after last segment: keep closest preceding segment visible
        for idx in range(len(self.segments) - 1, -1, -1):
            if t >= self.segments[idx]["start_sec"] - 1e-3:
                return idx
        return 0

    def _make_caption_mob(self, text: str) -> Any:
        from manim import DOWN

        mob = wrapped_text(
            text,
            max_chars=74,
            font_size=22,
            color=self.text_color,
            line_spacing=0.86,
            font_name=self.font_name,
            max_lines=2,
        )
        fit_to_box(mob, max_width=12.1, max_height=0.86)
        mob.move_to(DOWN * 3.15)
        mob.set_z_index(21)
        return mob

    def mount(self) -> None:
        """Mount the semi-transparent caption banner onto the scene at ``t=0``."""
        if not self.enabled or self._initialized:
            return
        from manim import DOWN, RoundedRectangle

        self._bar = RoundedRectangle(
            width=12.8,
            height=1.08,
            corner_radius=0.16,
            fill_color=self.bg_color,
            fill_opacity=0.86,
            stroke_color=self.accent_color,
            stroke_opacity=0.45,
            stroke_width=1.5,
        )
        self._bar.move_to(DOWN * 3.15)
        self._bar.set_z_index(20)
        self.scene.add(self._bar)
        self._initialized = True

        idx = self._segment_index_at(self.elapsed)
        if idx >= 0:
            self._current_segment_idx = idx
            self._current_text_mob = self._make_caption_mob(self.segments[idx]["text"])
            self.scene.add(self._current_text_mob)

    @property
    def current_time(self) -> float:
        """Return exact rendered scene time from Manim's renderer when available."""
        renderer = getattr(self.scene, "renderer", None)
        renderer_time = getattr(renderer, "time", None)
        if isinstance(renderer_time, (int, float)):
            return max(self.elapsed, float(renderer_time))
        return self.elapsed

    def _sync_clock(self) -> None:
        renderer = getattr(self.scene, "renderer", None)
        renderer_time = getattr(renderer, "time", None)
        if isinstance(renderer_time, (int, float)):
            self.elapsed = float(renderer_time)

    def _build_sync_animations(self, target_time: float, max_rt: float = 0.22) -> list[Any]:
        """Prepare caption transition animations if active segment changed at ``target_time``."""
        if not self.enabled or not self.segments:
            return []
        if not self._initialized:
            self.mount()

        idx = self._segment_index_at(target_time)
        if idx < 0 or idx == self._current_segment_idx:
            return []

        from manim import FadeIn, FadeOut

        new_mob = self._make_caption_mob(self.segments[idx]["text"])
        fade_rt = max(0.04, min(0.18, max_rt))
        anims: list[Any] = []
        if self._current_text_mob is not None:
            anims.append(FadeOut(self._current_text_mob, run_time=fade_rt))
        anims.append(FadeIn(new_mob, run_time=min(0.22, max_rt)))
        self._current_text_mob = new_mob
        self._current_segment_idx = idx
        return anims

    def play_synced(self, *animations: Any, run_time: float = 1.0) -> None:
        """Play main scene animations while keeping the bottom caption bar synchronized."""
        rt = max(0.05, float(run_time))
        if self.enabled and not self._initialized:
            self.mount()

        now = self.current_time
        caption_anims = self._build_sync_animations(now, max_rt=rt)
        all_anims = list(animations) + caption_anims
        if all_anims:
            self.scene.play(*all_anims, run_time=rt)
        else:
            self.scene.wait(rt)
        self.elapsed = now + rt
        self._sync_clock()

    def wait_synced(self, duration: float) -> None:
        """Wait for ``duration`` seconds while transitioning through all caption boundaries."""
        dur = float(duration)
        if dur <= 0.01:
            return
        if self.enabled and not self._initialized:
            self.mount()

        target_end = self.current_time + dur
        if not self.enabled or not self.segments:
            self.scene.wait(dur)
            self.elapsed = target_end
            self._sync_clock()
            return

        while self.current_time < target_end - 0.02:
            now = self.current_time
            remaining = target_end - now
            # Ensure caption matches current timestamp
            caption_anims = self._build_sync_animations(now, max_rt=min(0.22, remaining))
            if caption_anims:
                trans_rt = min(0.22, max(0.05, remaining))
                self.scene.play(*caption_anims, run_time=trans_rt)
                self.elapsed = now + trans_rt
                self._sync_clock()
                continue

            # Find next upcoming segment start strictly after current time
            next_boundary = target_end
            for seg in self.segments:
                if seg["start_sec"] > now + 0.02 and seg["start_sec"] < next_boundary:
                    next_boundary = seg["start_sec"]
                    break

            slice_dur = next_boundary - now
            if slice_dur > 0.02:
                self.scene.wait(slice_dur)
                self.elapsed = now + slice_dur
                self._sync_clock()
            else:
                break

    def finish_to(self, target_duration_sec: float) -> None:
        """Advance scene timeline cleanly to match ``target_duration_sec`` accurately."""
        remaining = float(target_duration_sec) - self.current_time
        if remaining > 0.02:
            self.wait_synced(remaining)
