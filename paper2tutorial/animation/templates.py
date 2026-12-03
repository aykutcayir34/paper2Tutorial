"""Deterministic, 3Blue1Brown-style Manim scene script generator for all visual types."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from paper2tutorial.models import SceneSpec, ThemeName, WordTiming


def _split_into_chunks(text: str, max_chunks: int = 4, words_per_chunk: int = 14) -> list[str]:
    """Split prose text into clean, readable chunks for fallback captions or cards."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    # Prefer sentence boundaries when available
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if len(sentences) >= 2:
        chunks: list[str] = []
        for sent in sentences:
            words = sent.split()
            if len(words) <= words_per_chunk + 4:
                chunks.append(sent)
            else:
                for i in range(0, len(words), words_per_chunk):
                    chunks.append(" ".join(words[i : i + words_per_chunk]))
        return chunks[:max_chunks]

    words = cleaned.split()
    chunks = [
        " ".join(words[i : i + words_per_chunk])
        for i in range(0, len(words), words_per_chunk)
    ]
    return chunks[:max_chunks]


def _resolve_caption_segments(
    scene: SceneSpec,
    duration_sec: float,
    show_captions: bool,
    caption_segments: Optional[list[WordTiming]],
) -> list[dict[str, Any]]:
    """Return normalized caption segment dicts covering ``duration_sec`` when captions are shown."""
    if not show_captions:
        return []

    if caption_segments:
        resolved = [
            {
                "text": seg.text.strip(),
                "start_sec": round(max(0.0, float(seg.start_sec)), 3),
                "end_sec": round(max(float(seg.start_sec) + 0.1, float(seg.end_sec)), 3),
            }
            for seg in caption_segments
            if seg.text.strip()
        ]
        if resolved:
            return resolved

    # Synthesize evenly-paced segments from on_screen_captions, narration_text, or title
    raw_lines = [line.strip() for line in scene.on_screen_captions if line.strip()]
    if not raw_lines:
        raw_lines = _split_into_chunks(scene.narration_text, max_chunks=8, words_per_chunk=14)
    if not raw_lines:
        raw_lines = [p.strip() for p in scene.key_points if p.strip()]
    if not raw_lines:
        raw_lines = [scene.title.strip() or "Tutorial Scene"]

    step = max(0.5, duration_sec / len(raw_lines))
    segments: list[dict[str, Any]] = []
    for idx, line in enumerate(raw_lines):
        start = round(idx * step, 3)
        end = round(min(duration_sec, (idx + 1) * step), 3)
        if end <= start:
            end = round(start + 0.2, 3)
        segments.append({"text": line, "start_sec": start, "end_sec": end})
    return segments


def _resolve_effective_visual_type(scene: SceneSpec) -> str:
    """Choose the best deterministic layout for ``scene.visual_type`` (including custom fallback)."""
    if scene.visual_type != "custom_manim":
        return scene.visual_type
    if scene.equations:
        return "math_derivation"
    if scene.diagram and scene.diagram.nodes:
        layers = {n.layer for n in scene.diagram.nodes}
        return "architecture" if (scene.diagram.layout == "layered" or len(layers) > 1) else "flowchart"
    if scene.metrics:
        return "bar_chart"
    return "concept_diagram"


def _build_payload(
    scene: SceneSpec,
    duration_sec: float,
    theme: ThemeName,
    show_captions: bool,
    caption_segments: Optional[list[WordTiming]],
) -> dict[str, Any]:
    """Serialize all scene parameters into a JSON-safe payload embedded in the Manim script."""
    diagram_dict: Optional[dict[str, Any]] = None
    if scene.diagram is not None:
        diagram_dict = scene.diagram.model_dump(mode="json")

    return {
        "scene_id": scene.scene_id,
        "index": scene.index,
        "title": scene.title,
        "visual_type": _resolve_effective_visual_type(scene),
        "narration_text": scene.narration_text,
        "on_screen_captions": list(scene.on_screen_captions),
        "key_points": list(scene.key_points),
        "equations": [eq.model_dump(mode="json") for eq in scene.equations],
        "diagram": diagram_dict,
        "metrics": [m.model_dump(mode="json") for m in scene.metrics],
        "visual_notes": scene.visual_notes,
        "duration_sec": round(max(1.0, float(duration_sec)), 3),
        "theme": theme,
        "show_captions": bool(show_captions),
        "caption_segments": _resolve_caption_segments(
            scene,
            duration_sec=max(1.0, float(duration_sec)),
            show_captions=show_captions,
            caption_segments=caption_segments,
        ),
    }


def _header_and_helpers_block() -> str:
    """Shared TutorialScene scaffold and timing/layout helper methods."""
    return '''
class TutorialScene(Scene):
    """Auto-generated deterministic 3Blue1Brown-style tutorial scene."""

    def construct(self) -> None:
        data = json.loads(SCENE_PAYLOAD_JSON)
        self.palette = get_theme(data["theme"])
        self.camera.background_color = self.palette.background

        self.duration_sec = float(data["duration_sec"])
        self.show_captions = bool(data["show_captions"])
        self.content_top = 2.6
        self.content_bottom = -2.1 if self.show_captions else -3.3
        self.content_center_y = (self.content_top + self.content_bottom) / 2.0
        self.content_height = self.content_top - self.content_bottom
        self.content_width = 12.6

        self.captions = CaptionOverlayManager(
            scene=self,
            caption_segments=data.get("caption_segments", []),
            bg_color=self.palette.caption_bg,
            text_color=self.palette.caption_text,
            accent_color=self.palette.primary,
            font_name=self.palette.font_name,
            enabled=self.show_captions,
        )
        if self.show_captions:
            self.captions.mount()

        # Scale visual beat durations gracefully so short scenes never overrun target duration.
        self._speed_scale = min(1.0, max(0.30, (self.duration_sec * 0.72) / 10.0))

        self._render_scene(data)
        self.captions.finish_to(self.duration_sec)

    def _rt(self, base: float) -> float:
        remaining = max(0.0, self.duration_sec - self.captions.current_time - 0.15)
        if remaining <= 0.08:
            return 0.08
        scaled = max(0.15, float(base) * self._speed_scale)
        return round(min(scaled, remaining), 3)

    def _can_animate(self, min_left: float = 0.30) -> bool:
        return (self.duration_sec - self.captions.current_time) > min_left

    def _play(self, *animations, run_time: float = 0.8) -> None:
        self.captions.play_synced(*animations, run_time=self._rt(run_time))

    def _wait(self, sec: float) -> None:
        remaining = max(0.0, self.duration_sec - self.captions.current_time - 0.05)
        actual = min(float(sec) * self._speed_scale, remaining)
        if actual > 0.05:
            self.captions.wait_synced(actual)

    def _show_header(self, data: dict) -> None:
        header = build_header_bar(
            title=data.get("title", "Tutorial"),
            scene_index=int(data.get("index", 0)),
            palette=self.palette,
        )
        self._play(FadeIn(header, shift=DOWN * 0.12), run_time=0.55)

    def _fallback_points(self, data: dict, limit: int = 5) -> list[str]:
        pts = [p.strip() for p in data.get("key_points", []) if p and p.strip()]
        if not pts:
            pts = [c.strip() for c in data.get("on_screen_captions", []) if c and c.strip()]
        if not pts:
            narration = (data.get("narration_text") or "").strip()
            if narration:
                parts = [s.strip() for s in narration.replace("!", ".").replace("?", ".").split(".") if s.strip()]
                pts = parts[:limit]
        if not pts:
            pts = [data.get("title") or "Core Paper Insight"]
        return pts[:limit]
'''


def _layout_title_card() -> str:
    return '''
    def _render_scene(self, data: dict) -> None:
        p = self.palette
        center = np.array([0.0, self.content_center_y + 0.15, 0.0])

        # Subtle geometric 3b1b background motif
        rings = VGroup(
            Circle(radius=2.3, stroke_color=p.primary, stroke_width=1.4, stroke_opacity=0.16, fill_color=p.primary, fill_opacity=0.03),
            Circle(radius=3.4, stroke_color=p.secondary, stroke_width=1.1, stroke_opacity=0.12),
            Circle(radius=4.5, stroke_color=p.primary, stroke_width=0.9, stroke_opacity=0.08),
        ).move_to(center)
        rings.set_z_index(-5)

        title_mob = wrapped_text(
            data.get("title") or "AI Paper Explainer",
            max_chars=36,
            font_size=42,
            color=p.text,
            line_spacing=0.9,
            font_name=p.font_name,
            weight="BOLD",
            max_lines=3,
        )
        fit_to_box(title_mob, max_width=self.content_width - 0.8, max_height=1.9)

        accent_bar = RoundedRectangle(
            width=min(6.4, max(3.0, title_mob.width * 0.72)),
            height=0.09,
            corner_radius=0.045,
            fill_color=p.primary,
            fill_opacity=1.0,
            stroke_width=0,
        )

        # Authors / subtitle badge
        notes = (data.get("visual_notes") or "").strip()
        key_points = [k.strip() for k in data.get("key_points", []) if k and k.strip()]
        badge_str = notes[:88] if notes else (key_points[0] if len(key_points) > 1 else "Research Paper Visual Walkthrough")
        badge_txt = wrapped_text(
            badge_str,
            max_chars=64,
            font_size=20,
            color=p.primary,
            font_name=p.font_name,
            weight="BOLD",
            max_lines=2,
        )
        fit_to_box(badge_txt, max_width=10.2, max_height=0.65)
        badge_bg = RoundedRectangle(
            width=badge_txt.width + 0.55,
            height=badge_txt.height + 0.28,
            corner_radius=0.18,
            fill_color=p.surface,
            fill_opacity=0.92,
            stroke_color=p.secondary,
            stroke_width=1.6,
        )
        badge_txt.move_to(badge_bg.get_center())
        badge = VGroup(badge_bg, badge_txt)

        # Hook / key-point highlights below the accent bar
        hook_items = key_points[1:4] if (not notes and len(key_points) > 1) else key_points[:3]
        if not hook_items:
            hook_items = self._fallback_points(data, limit=2)

        hook_group = VGroup()
        for item in hook_items[:3]:
            dot = Dot(radius=0.075, color=p.accent)
            txt = wrapped_text(
                item,
                max_chars=68,
                font_size=21,
                color=p.muted_text,
                font_name=p.font_name,
                max_lines=2,
            )
            fit_to_box(txt, max_width=10.6, max_height=0.65)
            row = VGroup(dot, txt).arrange(RIGHT, buff=0.18)
            hook_group.add(row)
        if len(hook_group) > 0:
            hook_group.arrange(DOWN, aligned_edge=LEFT, buff=0.22)

        hero = VGroup(badge, title_mob, accent_bar)
        if len(hook_group) > 0:
            hero.add(hook_group)
        hero.arrange(DOWN, buff=0.36)
        fit_to_box(hero, max_width=self.content_width - 0.4, max_height=self.content_height - 0.15)
        hero.move_to(np.array([0.0, self.content_center_y, 0.0]))

        self._play(FadeIn(rings, scale=0.88), FadeIn(badge, shift=DOWN * 0.2), run_time=0.7)
        self._play(FadeIn(title_mob, shift=UP * 0.2), GrowFromCenter(accent_bar), run_time=0.9)
        for row in hook_group:
            if self._can_animate(0.35):
                self._play(FadeIn(row, shift=UP * 0.18), run_time=0.55)
            else:
                self.add(row)
        if self._can_animate(0.8):
            self._play(Indicate(accent_bar, color=p.highlight, scale_factor=1.06), run_time=0.65)
'''


def _layout_flowchart() -> str:
    return '''
    def _render_scene(self, data: dict) -> None:
        p = self.palette
        self._show_header(data)

        diagram = data.get("diagram") or {}
        raw_nodes = list(diagram.get("nodes") or [])
        raw_edges = list(diagram.get("edges") or [])
        layout_mode = diagram.get("layout") or "horizontal"
        highlights = list(diagram.get("highlight_sequence") or [])

        if not raw_nodes:
            pts = self._fallback_points(data, limit=4)
            categories = ["input", "process", "model", "output"]
            for idx, pt in enumerate(pts):
                raw_nodes.append({
                    "id": f"n{idx + 1}",
                    "label": pt[:38],
                    "sublabel": pt[38:82] if len(pt) > 38 else "",
                    "category": categories[min(idx, len(categories) - 1)],
                    "layer": idx,
                })
            for idx in range(len(raw_nodes) - 1):
                raw_edges.append({"source": f"n{idx + 1}", "target": f"n{idx + 2}", "label": ""})

        nodes = raw_nodes[:6]
        node_ids = {n["id"] for n in nodes}
        edges = [e for e in raw_edges if e.get("source") in node_ids and e.get("target") in node_ids]
        if not edges and len(nodes) > 1:
            edges = [
                {"source": nodes[i]["id"], "target": nodes[i + 1]["id"], "label": ""}
                for i in range(len(nodes) - 1)
            ]

        n_count = len(nodes)
        positions: dict[str, np.ndarray] = {}
        cy = self.content_center_y

        if layout_mode == "vertical" and n_count <= 4:
            box_w = 5.8
            box_h = min(1.05, (self.content_height - 0.35 * (n_count - 1)) / max(1, n_count))
            gap_y = box_h + 0.38
            start_y = cy + (n_count - 1) * gap_y / 2.0
            for i, node in enumerate(nodes):
                positions[node["id"]] = np.array([0.0, start_y - i * gap_y, 0.0])
        elif n_count <= 3 or (n_count == 4 and layout_mode == "horizontal"):
            gap_x = 0.95
            box_w = min(3.1, (self.content_width - gap_x * (n_count - 1) - 0.4) / max(1, n_count))
            box_h = 1.35
            step_x = box_w + gap_x
            start_x = -(n_count - 1) * step_x / 2.0
            for i, node in enumerate(nodes):
                positions[node["id"]] = np.array([start_x + i * step_x, cy, 0.0])
        else:
            # Clean 2-row snake grid for 4-6 nodes
            top_n = (n_count + 1) // 2
            bot_n = n_count - top_n
            gap_x = 1.15
            cols = max(top_n, bot_n)
            box_w = min(3.15, (self.content_width - gap_x * (cols - 1) - 0.5) / max(1, cols))
            box_h = min(1.22, (self.content_height - 1.05) / 2.0)
            row_offset = (box_h + 0.88) / 2.0
            step_x = box_w + gap_x

            top_start = -(top_n - 1) * step_x / 2.0
            for i in range(top_n):
                positions[nodes[i]["id"]] = np.array([top_start + i * step_x, cy + row_offset, 0.0])

            bot_start = -(bot_n - 1) * step_x / 2.0
            # Snake order: right-to-left on bottom row for clean non-crossing flow
            for j in range(bot_n):
                idx = top_n + j
                col = (bot_n - 1 - j)
                positions[nodes[idx]["id"]] = np.array([bot_start + col * step_x, cy - row_offset, 0.0])

        node_mobs: dict[str, VGroup] = {}
        all_nodes_group = VGroup()
        for idx, node in enumerate(nodes):
            stroke = p.category_color(node.get("category", "process"))
            mob = build_node_box(
                label=node.get("label", f"Step {idx + 1}"),
                sublabel=node.get("sublabel", ""),
                fill_color=p.surface,
                stroke_color=stroke,
                text_color=p.text,
                sublabel_color=p.muted_text,
                width=box_w,
                height=box_h,
                font_name=p.font_name,
            )
            badge_circle = Circle(radius=0.17, fill_color=stroke, fill_opacity=1.0, stroke_width=0)
            badge_num = Text(str(idx + 1), font_size=14, color=p.background, font=p.font_name, weight="BOLD")
            badge_num.move_to(badge_circle.get_center())
            badge = VGroup(badge_circle, badge_num)
            badge.move_to(mob[0].get_corner(UL) + np.array([0.08, -0.08, 0.0]))
            full_node = VGroup(mob, badge)
            full_node.move_to(positions[node["id"]])
            node_mobs[node["id"]] = full_node
            all_nodes_group.add(full_node)

        # Build clean directed arrows anchored to box boundaries
        edge_mobs: list[tuple[Any, Any]] = []
        edge_group = VGroup()
        for edge in edges:
            src_box = node_mobs[edge["source"]][0][0]
            dst_box = node_mobs[edge["target"]][0][0]
            vec = dst_box.get_center() - src_box.get_center()
            if abs(vec[0]) >= abs(vec[1]):
                start_pt = src_box.get_right() if vec[0] >= 0 else src_box.get_left()
                end_pt = dst_box.get_left() if vec[0] >= 0 else dst_box.get_right()
            else:
                start_pt = src_box.get_bottom() if vec[1] <= 0 else src_box.get_top()
                end_pt = dst_box.get_top() if vec[1] <= 0 else dst_box.get_bottom()

            arrow = Arrow(
                start=start_pt,
                end=end_pt,
                buff=0.10,
                color=p.muted_text,
                stroke_width=2.6,
                max_tip_length_to_length_ratio=0.18,
            )
            lbl_mob = None
            lbl_text = (edge.get("label") or "").strip()
            if lbl_text:
                lbl_txt = wrapped_text(lbl_text, max_chars=16, font_size=11, color=p.text, font_name=p.font_name, max_lines=1)
                lbl_bg = RoundedRectangle(
                    width=lbl_txt.width + 0.18,
                    height=lbl_txt.height + 0.10,
                    corner_radius=0.07,
                    fill_color=p.background,
                    fill_opacity=0.94,
                    stroke_color=p.primary,
                    stroke_width=1.0,
                )
                lbl_txt.move_to(lbl_bg.get_center())
                lbl_mob = VGroup(lbl_bg, lbl_txt)
                fit_to_box(lbl_mob, max_width=max(0.55, arrow.get_length() * 0.90), max_height=0.32)
                lbl_mob.move_to(arrow.get_center() + UP * 0.24)
                edge_group.add(lbl_mob)
            edge_group.add(arrow)
            edge_mobs.append((arrow, lbl_mob))

        diagram_group = VGroup(all_nodes_group, edge_group)
        fit_to_box(diagram_group, max_width=self.content_width, max_height=self.content_height - 0.15)
        diagram_group.move_to(np.array([0.0, cy, 0.0]))

        # Animate nodes and arrows smoothly
        for node in nodes:
            if self._can_animate(0.35):
                self._play(FadeIn(node_mobs[node["id"]], shift=UP * 0.15), run_time=0.45)
            else:
                self.add(node_mobs[node["id"]])

        for arrow, lbl_mob in edge_mobs:
            anims = [GrowArrow(arrow)]
            if lbl_mob is not None:
                anims.append(FadeIn(lbl_mob))
            if self._can_animate(0.3):
                self._play(*anims, run_time=0.35)
            else:
                self.add(arrow)
                if lbl_mob is not None:
                    self.add(lbl_mob)

        # Sequential spotlight walk through highlight_sequence (or all nodes)
        walk_ids = [nid for nid in highlights if nid in node_mobs] or [n["id"] for n in nodes]
        for nid in walk_ids:
            if not self._can_animate(0.55):
                break
            target = node_mobs[nid][0][0]
            self._play(
                Circumscribe(target, color=p.highlight, fade_out=True, buff=0.08),
                Indicate(node_mobs[nid], color=p.highlight, scale_factor=1.04),
                run_time=0.75,
            )
'''


def _layout_architecture() -> str:
    return '''
    def _render_scene(self, data: dict) -> None:
        p = self.palette
        self._show_header(data)

        diagram = data.get("diagram") or {}
        raw_nodes = list(diagram.get("nodes") or [])
        raw_edges = list(diagram.get("edges") or [])
        highlights = list(diagram.get("highlight_sequence") or [])

        if not raw_nodes:
            pts = self._fallback_points(data, limit=4)
            defaults = [
                ("input", "Input Representation", 0),
                ("model", "Core Neural Module", 1),
                ("math", "Attention / Computation", 2),
                ("output", "Output Prediction", 3),
            ]
            for idx, (cat, default_lbl, lyr) in enumerate(defaults):
                lbl = pts[idx][:34] if idx < len(pts) else default_lbl
                sub = pts[idx][34:72] if idx < len(pts) and len(pts[idx]) > 34 else cat.title()
                raw_nodes.append({"id": f"arch_{idx}", "label": lbl, "sublabel": sub, "category": cat, "layer": lyr})
            for idx in range(len(raw_nodes) - 1):
                raw_edges.append({"source": f"arch_{idx}", "target": f"arch_{idx + 1}", "label": ""})

        nodes = raw_nodes[:8]
        node_ids = {n["id"] for n in nodes}
        edges = [e for e in raw_edges if e.get("source") in node_ids and e.get("target") in node_ids]

        # Group nodes into layers; if all share one layer, derive clean stages from category/order
        raw_layers = {int(n.get("layer", 0)) for n in nodes}
        cat_rank = {"input": 0, "process": 1, "model": 2, "math": 2, "decision": 3, "output": 4}
        layer_buckets: dict[int, list[dict]] = {}
        if len(raw_layers) > 1:
            for n in nodes:
                layer_buckets.setdefault(int(n.get("layer", 0)), []).append(n)
        else:
            distinct_ranks = {cat_rank.get(n.get("category", "process"), 1) for n in nodes}
            if len(distinct_ranks) > 1:
                for n in nodes:
                    layer_buckets.setdefault(cat_rank.get(n.get("category", "process"), 1), []).append(n)
            else:
                for idx, n in enumerate(nodes):
                    layer_buckets.setdefault(idx, []).append(n)

        ordered_layer_keys = sorted(layer_buckets.keys())
        num_layers = len(ordered_layer_keys)
        max_per_layer = max(len(layer_buckets[k]) for k in ordered_layer_keys)

        gap_x = 0.72
        col_w = min(2.75, (self.content_width - gap_x * (num_layers - 1) - 0.5) / max(1, num_layers))
        box_w = max(1.65, col_w - 0.24)
        usable_h = self.content_height - 0.72
        box_h = min(1.15, (usable_h - 0.26 * (max_per_layer - 1)) / max(1, max_per_layer))

        step_x = col_w + gap_x
        start_x = -(num_layers - 1) * step_x / 2.0
        cy = self.content_center_y - 0.12

        layer_frames = VGroup()
        node_mobs: dict[str, VGroup] = {}
        all_nodes = VGroup()

        for col_idx, lkey in enumerate(ordered_layer_keys):
            col_nodes = layer_buckets[lkey]
            cx = start_x + col_idx * step_x
            primary_cat = col_nodes[0].get("category", "process")
            col_accent = p.category_color(primary_cat)

            frame_h = min(self.content_height - 0.18, len(col_nodes) * box_h + max(0, len(col_nodes) - 1) * 0.28 + 0.78)
            col_bg = RoundedRectangle(
                width=col_w,
                height=frame_h,
                corner_radius=0.16,
                fill_color=col_accent,
                fill_opacity=0.07,
                stroke_color=col_accent,
                stroke_opacity=0.35,
                stroke_width=1.4,
            )
            col_bg.move_to(np.array([cx, cy, 0.0]))

            tag_txt = wrapped_text(
                f"L{col_idx + 1} · {primary_cat.upper()}",
                max_chars=18,
                font_size=13,
                color=col_accent,
                font_name=p.font_name,
                weight="BOLD",
                max_lines=1,
            )
            fit_to_box(tag_txt, max_width=col_w - 0.2, max_height=0.28)
            tag_txt.next_to(col_bg.get_top(), DOWN, buff=0.10)
            layer_frames.add(VGroup(col_bg, tag_txt))

            n_in_col = len(col_nodes)
            gap_y = box_h + 0.26
            top_y = cy - 0.12 + (n_in_col - 1) * gap_y / 2.0
            for r_idx, node in enumerate(col_nodes):
                stroke = p.category_color(node.get("category", "process"))
                mob = build_node_box(
                    label=node.get("label", "Block"),
                    sublabel=node.get("sublabel", ""),
                    fill_color=p.surface,
                    stroke_color=stroke,
                    text_color=p.text,
                    sublabel_color=p.muted_text,
                    width=box_w,
                    height=box_h,
                    font_name=p.font_name,
                )
                mob.move_to(np.array([cx, top_y - r_idx * gap_y, 0.0]))
                node_mobs[node["id"]] = mob
                all_nodes.add(mob)

        # Auto-connect adjacent layers if edges were omitted
        if not edges and num_layers > 1:
            for col_idx in range(num_layers - 1):
                src_list = layer_buckets[ordered_layer_keys[col_idx]]
                dst_list = layer_buckets[ordered_layer_keys[col_idx + 1]]
                edges.append({"source": src_list[0]["id"], "target": dst_list[0]["id"], "label": ""})

        edge_lines: list[Any] = []
        edge_group = VGroup()
        for edge in edges:
            src_box = node_mobs[edge["source"]][0]
            dst_box = node_mobs[edge["target"]][0]
            vec = dst_box.get_center() - src_box.get_center()
            if abs(vec[0]) >= abs(vec[1]):
                start_pt = src_box.get_right() if vec[0] >= 0 else src_box.get_left()
                end_pt = dst_box.get_left() if vec[0] >= 0 else dst_box.get_right()
            else:
                start_pt = src_box.get_bottom() if vec[1] <= 0 else src_box.get_top()
                end_pt = dst_box.get_top() if vec[1] <= 0 else dst_box.get_bottom()

            arrow = Arrow(
                start=start_pt,
                end=end_pt,
                buff=0.08,
                color=p.muted_text,
                stroke_width=2.4,
                max_tip_length_to_length_ratio=0.20,
            )
            edge_lines.append(arrow)
            edge_group.add(arrow)

            lbl_text = (edge.get("label") or "").strip()
            if lbl_text:
                lbl_mob = wrapped_text(lbl_text, max_chars=12, font_size=11, color=p.highlight, font_name=p.font_name, max_lines=1)
                fit_to_box(lbl_mob, max_width=max(0.45, arrow.get_length() * 0.90), max_height=0.24)
                lbl_mob.move_to(arrow.get_center() + UP * 0.22)
                edge_group.add(lbl_mob)

        full_arch = VGroup(layer_frames, all_nodes, edge_group)
        fit_to_box(full_arch, max_width=self.content_width, max_height=self.content_height - 0.12)
        full_arch.move_to(np.array([0.0, self.content_center_y, 0.0]))

        # Stage 1: Reveal architecture layers left-to-right
        for col_idx, lkey in enumerate(ordered_layer_keys):
            col_node_anims = [FadeIn(node_mobs[n["id"]], shift=UP * 0.14) for n in layer_buckets[lkey]]
            if self._can_animate(0.35):
                self._play(FadeIn(layer_frames[col_idx]), *col_node_anims, run_time=0.55)
            else:
                self.add(layer_frames[col_idx])
                for n in layer_buckets[lkey]:
                    self.add(node_mobs[n["id"]])

        if len(edge_group) > 0:
            if self._can_animate(0.4):
                self._play(*[GrowArrow(arr) for arr in edge_lines], FadeIn(edge_group), run_time=0.6)
            else:
                self.add(edge_group)

        # Stage 2: Animated forward-pass data-flow pulse along edges
        for arr in edge_lines[:6]:
            if not self._can_animate(0.55):
                break
            pulse_path = Line(arr.get_start(), arr.get_end(), stroke_color=p.highlight, stroke_width=4.0)
            tracer = Dot(radius=0.09, color=p.highlight).move_to(arr.get_start())
            self._play(
                ShowPassingFlash(pulse_path, time_width=0.55),
                MoveAlongPath(tracer, Line(arr.get_start(), arr.get_end())),
                run_time=0.55,
            )
            self.remove(tracer)

        # Stage 3: Highlight key blocks
        walk_ids = [nid for nid in highlights if nid in node_mobs] or [n["id"] for n in nodes[:4]]
        for nid in walk_ids:
            if not self._can_animate(0.55):
                break
            self._play(Indicate(node_mobs[nid], color=p.highlight, scale_factor=1.05), run_time=0.6)
'''


def _layout_math_derivation() -> str:
    return '''
    def _render_scene(self, data: dict) -> None:
        p = self.palette
        self._show_header(data)

        raw_eqs = list(data.get("equations") or [])
        if not raw_eqs:
            pts = self._fallback_points(data, limit=2)
            for idx, pt in enumerate(pts):
                raw_eqs.append({
                    "latex": "",
                    "plain_text": pt,
                    "explanation": data.get("visual_notes") or f"Key mathematical insight {idx + 1}",
                })

        steps = raw_eqs[:4]
        total_steps = len(steps)
        cy = self.content_center_y
        active_group = None

        for idx, step in enumerate(steps):
            eq_mob = safe_math_mobject(
                latex_str=step.get("latex", ""),
                plain_text=step.get("plain_text", ""),
                color=p.math_color,
                font_size=46,
                font_name=p.font_name,
            )
            fit_to_box(eq_mob, max_width=self.content_width - 1.4, max_height=1.75)

            card_w = min(self.content_width - 0.5, max(6.8, eq_mob.width + 1.2))
            card_h = max(1.35, eq_mob.height + 0.65)
            eq_card = RoundedRectangle(
                width=card_w,
                height=card_h,
                corner_radius=0.18,
                fill_color=p.surface,
                fill_opacity=0.92,
                stroke_color=p.primary,
                stroke_width=2.2,
            )
            eq_mob.move_to(eq_card.get_center())

            step_pill = None
            if total_steps > 1:
                pill_txt = wrapped_text(
                    f"Step {idx + 1} / {total_steps}",
                    max_chars=18,
                    font_size=15,
                    color=p.background,
                    font_name=p.font_name,
                    weight="BOLD",
                    max_lines=1,
                )
                pill_bg = RoundedRectangle(
                    width=pill_txt.width + 0.36,
                    height=0.36,
                    corner_radius=0.12,
                    fill_color=p.accent,
                    fill_opacity=1.0,
                    stroke_width=0,
                )
                pill_txt.move_to(pill_bg.get_center())
                step_pill = VGroup(pill_bg, pill_txt)

            expl_text = (step.get("explanation") or "").strip()
            expl_group = None
            if expl_text:
                expl_mob = wrapped_text(
                    expl_text,
                    max_chars=66,
                    font_size=22,
                    color=p.text,
                    line_spacing=0.88,
                    font_name=p.font_name,
                    max_lines=3,
                )
                fit_to_box(expl_mob, max_width=self.content_width - 1.2, max_height=1.25)
                expl_bg = RoundedRectangle(
                    width=min(self.content_width - 0.6, max(6.4, expl_mob.width + 0.7)),
                    height=expl_mob.height + 0.42,
                    corner_radius=0.14,
                    fill_color=p.surface,
                    fill_opacity=0.72,
                    stroke_color=p.secondary,
                    stroke_opacity=0.55,
                    stroke_width=1.4,
                )
                expl_mob.move_to(expl_bg.get_center())
                expl_group = VGroup(expl_bg, expl_mob)

            eq_block = VGroup(eq_card, eq_mob)
            full_step = VGroup()
            if step_pill is not None:
                full_step.add(step_pill)
            full_step.add(eq_block)
            if expl_group is not None:
                full_step.add(expl_group)
            full_step.arrange(DOWN, buff=0.32)
            fit_to_box(full_step, max_width=self.content_width - 0.2, max_height=self.content_height - 0.18)
            full_step.move_to(np.array([0.0, cy, 0.0]))

            glow = SurroundingRectangle(eq_mob, color=p.highlight, buff=0.18, corner_radius=0.10, stroke_width=2.6)

            if active_group is not None:
                if self._can_animate(0.4):
                    self._play(FadeOut(active_group, shift=UP * 0.2), run_time=0.4)
                else:
                    self.remove(active_group)

            if step_pill is not None:
                if self._can_animate(0.4):
                    self._play(FadeIn(step_pill, shift=DOWN * 0.1), FadeIn(eq_card), run_time=0.45)
                else:
                    self.add(step_pill, eq_card)
            else:
                if self._can_animate(0.35):
                    self._play(FadeIn(eq_card), run_time=0.4)
                else:
                    self.add(eq_card)

            if self._can_animate(0.5):
                self._play(Write(eq_mob), run_time=0.95)
            else:
                self.add(eq_mob)

            if self._can_animate(0.45):
                self._play(Create(glow), run_time=0.45)
            else:
                self.add(glow)

            if expl_group is not None:
                if self._can_animate(0.4):
                    self._play(FadeIn(expl_group, shift=UP * 0.16), run_time=0.55)
                else:
                    self.add(expl_group)

            active_group = VGroup(full_step, glow)

            if idx < total_steps - 1:
                hold_share = max(0.35, (self.duration_sec * 0.55) / total_steps - 1.2)
                self._wait(hold_share)
            elif self._can_animate(0.7):
                self._play(Indicate(eq_mob, color=p.highlight, scale_factor=1.04), run_time=0.6)
'''


def _layout_bar_chart() -> str:
    return '''
    def _render_scene(self, data: dict) -> None:
        p = self.palette
        self._show_header(data)

        raw_metrics = list(data.get("metrics") or [])
        if not raw_metrics:
            pts = self._fallback_points(data, limit=3)
            raw_metrics = [
                {"label": "Baseline", "value": 72.0, "unit": "%", "is_ours": False},
                {"label": "Prior SOTA", "value": 81.5, "unit": "%", "is_ours": False},
                {"label": (pts[0][:18] if pts else "Proposed"), "value": 89.4, "unit": "%", "is_ours": True},
            ]

        metrics = raw_metrics[:6]
        values = [max(0.0, float(m.get("value", 0.0))) for m in metrics]
        max_val = max(values) if values else 1.0
        if max_val <= 0.0:
            max_val = 1.0
        y_ceiling = max_val * 1.18

        chart_w = 10.2
        chart_h = min(3.35, self.content_height - 1.25)
        origin_x = -chart_w / 2.0 + 0.35
        base_y = self.content_bottom + 0.85

        x_axis = Line(
            start=np.array([origin_x, base_y, 0.0]),
            end=np.array([origin_x + chart_w, base_y, 0.0]),
            color=p.muted_text,
            stroke_width=2.2,
        )
        y_axis = Line(
            start=np.array([origin_x, base_y, 0.0]),
            end=np.array([origin_x, base_y + chart_h, 0.0]),
            color=p.muted_text,
            stroke_width=2.2,
        )

        grid_group = VGroup(x_axis, y_axis)
        for frac in (0.25, 0.50, 0.75, 1.0):
            gy = base_y + frac * chart_h
            gline = DashedLine(
                start=np.array([origin_x, gy, 0.0]),
                end=np.array([origin_x + chart_w, gy, 0.0]),
                color=p.muted_text,
                stroke_opacity=0.22,
                stroke_width=1.2,
            )
            tick_val = y_ceiling * frac
            tick_str = f"{tick_val:.0f}" if tick_val >= 10 else f"{tick_val:.1f}"
            tick_lbl = Text(tick_str, font_size=14, color=p.muted_text, font=p.font_name)
            tick_lbl.next_to(gline.get_left(), LEFT, buff=0.14)
            grid_group.add(gline, tick_lbl)

        n_bars = len(metrics)
        slot_w = chart_w / max(1, n_bars)
        bar_w = min(1.35, slot_w * 0.56)

        bars = []
        value_labels = []
        x_labels = []
        ours_targets = []

        for idx, m in enumerate(metrics):
            val = max(0.0, float(m.get("value", 0.0)))
            unit = (m.get("unit") or "").strip()
            is_ours = bool(m.get("is_ours", False))
            bar_h = max(0.08, (val / y_ceiling) * chart_h)
            cx = origin_x + (idx + 0.5) * slot_w

            fill_col = p.success if is_ours else (p.primary if idx % 2 == 0 else p.secondary)
            stroke_col = p.highlight if is_ours else fill_col

            bar = RoundedRectangle(
                width=bar_w,
                height=bar_h,
                corner_radius=0.08,
                fill_color=fill_col,
                fill_opacity=0.95 if is_ours else 0.80,
                stroke_color=stroke_col,
                stroke_width=3.2 if is_ours else 1.5,
            )
            bar.move_to(np.array([cx, base_y + bar_h / 2.0, 0.0]))
            bars.append(bar)

            val_str = f"{val:g}{unit}" if (not unit or unit in ("%", "x", "×")) else f"{val:g} {unit}"
            val_prefix = "★ " if is_ours else ""
            val_mob = Text(
                f"{val_prefix}{val_str}",
                font_size=19 if is_ours else 17,
                color=p.highlight if is_ours else p.text,
                font=p.font_name,
                weight="BOLD" if is_ours else "NORMAL",
            )
            fit_to_box(val_mob, max_width=slot_w - 0.10, max_height=0.38)
            val_mob.next_to(bar, UP, buff=0.12)
            value_labels.append(val_mob)

            xlbl = wrapped_text(
                str(m.get("label", f"M{idx + 1}")),
                max_chars=max(10, int(slot_w * 8.0)),
                font_size=16,
                color=p.highlight if is_ours else p.text,
                font_name=p.font_name,
                weight="BOLD" if is_ours else "NORMAL",
                max_lines=2,
            )
            fit_to_box(xlbl, max_width=slot_w - 0.14, max_height=0.58)
            xlbl.next_to(np.array([cx, base_y, 0.0]), DOWN, buff=0.14)
            x_labels.append(xlbl)

            if is_ours:
                ours_targets.append(VGroup(bar, val_mob))

        chart_all = VGroup(grid_group, *bars, *value_labels, *x_labels)
        fit_to_box(chart_all, max_width=self.content_width - 0.2, max_height=self.content_height - 0.12)
        chart_all.move_to(np.array([0.0, self.content_center_y, 0.0]))

        self._play(Create(x_axis), Create(y_axis), FadeIn(grid_group), run_time=0.65)
        self._play(*[FadeIn(xl) for xl in x_labels], run_time=0.45)

        for bar, vlbl in zip(bars, value_labels):
            if self._can_animate(0.35):
                self._play(GrowFromEdge(bar, DOWN), FadeIn(vlbl, shift=UP * 0.10), run_time=0.5)
            else:
                self.add(bar, vlbl)

        for target in ours_targets:
            if self._can_animate(0.65):
                self._play(
                    Circumscribe(target[0], color=p.highlight, fade_out=True, buff=0.08),
                    Indicate(target[1], color=p.highlight, scale_factor=1.12),
                    run_time=0.75,
                )
'''


def _layout_cards(is_summary: bool) -> str:
    badge_color_expr = "p.success" if is_summary else "p.primary"
    accent_cycle_expr = (
        "[p.success, p.primary, p.secondary, p.accent]"
        if is_summary
        else "[p.primary, p.secondary, p.accent, p.success]"
    )
    prefix_expr = '"✓"' if is_summary else 'str(idx + 1)'
    return f'''
    def _render_scene(self, data: dict) -> None:
        p = self.palette
        self._show_header(data)

        points = self._fallback_points(data, limit=6)
        n = len(points)
        cols = 1 if n <= 3 else 2
        rows = (n + cols - 1) // cols

        gap_x = 0.45
        gap_y = 0.28
        card_w = min(11.4, (self.content_width - gap_x * (cols - 1) - 0.3) / cols)
        card_h = min(1.38, (self.content_height - gap_y * (rows - 1) - 0.25) / max(1, rows))
        accents = {accent_cycle_expr}

        cards = []
        for idx, text in enumerate(points):
            accent = accents[idx % len(accents)]
            bg = RoundedRectangle(
                width=card_w,
                height=card_h,
                corner_radius=0.14,
                fill_color=p.surface,
                fill_opacity=0.92,
                stroke_color=accent,
                stroke_opacity=0.55,
                stroke_width=1.8,
            )
            strip = RoundedRectangle(
                width=0.10,
                height=card_h - 0.22,
                corner_radius=0.05,
                fill_color=accent,
                fill_opacity=1.0,
                stroke_width=0,
            )
            strip.align_to(bg, LEFT).shift(RIGHT * 0.14)

            badge_r = min(0.24, card_h * 0.24)
            badge_circle = Circle(radius=badge_r, fill_color={badge_color_expr}, fill_opacity=0.95, stroke_width=0)
            badge_txt = Text({prefix_expr}, font_size=18, color=p.background, font=p.font_name, weight="BOLD")
            fit_to_box(badge_txt, max_width=badge_r * 1.4, max_height=badge_r * 1.4)
            badge_txt.move_to(badge_circle.get_center())
            badge = VGroup(badge_circle, badge_txt)
            badge.next_to(strip, RIGHT, buff=0.22)

            text_avail_w = max(2.2, card_w - (badge_r * 2 + 0.95))
            chars = max(28, int(text_avail_w * 7.8))
            body = wrapped_text(
                text,
                max_chars=chars,
                font_size=22 if cols == 1 else 19,
                color=p.text,
                line_spacing=0.86,
                font_name=p.font_name,
                max_lines=3,
            )
            fit_to_box(body, max_width=text_avail_w, max_height=card_h - 0.24)
            body.next_to(badge, RIGHT, buff=0.24)

            card = VGroup(bg, strip, badge, body)
            cards.append(card)

        grid = VGroup()
        for idx, card in enumerate(cards):
            r = idx // cols
            c = idx % cols
            x = (c - (cols - 1) / 2.0) * (card_w + gap_x)
            y = ((rows - 1) / 2.0 - r) * (card_h + gap_y)
            card.move_to(np.array([x, y, 0.0]))
            grid.add(card)

        fit_to_box(grid, max_width=self.content_width - 0.2, max_height=self.content_height - 0.15)
        grid.move_to(np.array([0.0, self.content_center_y, 0.0]))

        for card in cards:
            if self._can_animate(0.35):
                self._play(FadeIn(card, shift=UP * 0.20), run_time=0.52)
            else:
                self.add(card)

        # Gentle highlight sweep over cards
        for card in cards[:4]:
            if not self._can_animate(0.6):
                break
            self._play(Indicate(card[2], color=p.highlight, scale_factor=1.15), run_time=0.55)
'''


def generate_template_script(
    scene: SceneSpec,
    duration_sec: float,
    theme: ThemeName = "3b1b_dark",
    show_captions: bool = False,
    caption_segments: Optional[list[WordTiming]] = None,
) -> str:
    """Generate a standalone, executable Manim Python script for ``scene``.

    The generated script defines ``class TutorialScene(Scene)``, uses the selected
    ``ThemePalette``, reserves non-overlapping header and bottom caption areas, and
    synchronizes captions and total runtime accurately to ``duration_sec``.
    """
    payload = _build_payload(
        scene=scene,
        duration_sec=duration_sec,
        theme=theme,
        show_captions=show_captions,
        caption_segments=caption_segments,
    )
    effective_type = payload["visual_type"]

    if effective_type == "title_card":
        layout_code = _layout_title_card()
    elif effective_type == "flowchart":
        layout_code = _layout_flowchart()
    elif effective_type == "architecture":
        layout_code = _layout_architecture()
    elif effective_type == "math_derivation":
        layout_code = _layout_math_derivation()
    elif effective_type == "bar_chart":
        layout_code = _layout_bar_chart()
    elif effective_type == "summary":
        layout_code = _layout_cards(is_summary=True)
    else:
        layout_code = _layout_cards(is_summary=False)

    payload_json_literal = repr(json.dumps(payload, ensure_ascii=False))

    script = (
        '"""Auto-generated Manim TutorialScene script by paper2Tutorial."""\n\n'
        "from __future__ import annotations\n\n"
        "import json\n"
        "import numpy as np\n"
        "from manim import *\n\n"
        "from paper2tutorial.animation.primitives import (\n"
        "    CaptionOverlayManager,\n"
        "    build_header_bar,\n"
        "    build_node_box,\n"
        "    fit_to_box,\n"
        "    safe_math_mobject,\n"
        "    wrapped_text,\n"
        ")\n"
        "from paper2tutorial.animation.themes import get_theme\n\n"
        f"SCENE_PAYLOAD_JSON = {payload_json_literal}\n"
        + _header_and_helpers_block()
        + layout_code
    )
    return script
