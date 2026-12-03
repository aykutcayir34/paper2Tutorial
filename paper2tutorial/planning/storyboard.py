"""StoryboardPlanner: creates and rebalances duration-budgeted multi-scene storyboards."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Optional

from paper2tutorial.analysis.prompts import (
    build_compress_narration_prompts,
    build_expand_narration_prompts,
    build_storyboard_prompts,
)
from paper2tutorial.config import PipelineConfig
from paper2tutorial.exceptions import DurationBudgetError, LLMError
from paper2tutorial.models import (
    Language,
    PaperAnalysis,
    SceneSpec,
    Storyboard,
    VisualType,
)
from paper2tutorial.planning.duration_budget import DurationBudgeter

if TYPE_CHECKING:
    from paper2tutorial.llm import BaseLLMProvider

_ABBREV_PATTERN = re.compile(
    r"\b(?:e\.g|i\.e|et al|Fig|Eq|Sec|Dr|Prof|vs|etc|No|Vol)\.$",
    re.IGNORECASE,
)

# Priority order for expanding scenes when total duration is too short.
_EXPAND_PRIORITY: dict[VisualType, int] = {
    "math_derivation": 0,
    "architecture": 1,
    "flowchart": 2,
    "concept_diagram": 3,
    "bar_chart": 4,
    "custom_manim": 5,
    "summary": 6,
    "title_card": 7,
}


def split_into_captions(text: str, max_words_per_caption: int = 14) -> list[str]:
    """Split narration text into readable, balanced on-screen caption chunks."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    max_words = max(4, max_words_per_caption)
    sentences = _split_sentences(cleaned)
    captions: list[str] = []

    for sentence in sentences:
        words = sentence.split()
        if len(words) <= max_words:
            captions.append(sentence)
            continue

        # Try splitting long sentences along natural punctuation clauses first.
        clauses = _split_clauses(sentence)
        buffer: list[str] = []
        for clause in clauses:
            clause_words = clause.split()
            if buffer and len(buffer) + len(clause_words) <= max_words:
                buffer.extend(clause_words)
            else:
                if buffer:
                    captions.append(" ".join(buffer))
                    buffer = []
                if len(clause_words) <= max_words:
                    buffer = list(clause_words)
                else:
                    captions.extend(_chunk_words_balanced(clause_words, max_words))

        if buffer:
            captions.append(" ".join(buffer))

    return [cap.strip() for cap in captions if cap.strip()]


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting decimals and common abbreviations."""
    tokens = text.split(" ")
    sentences: list[str] = []
    current: list[str] = []

    for token in tokens:
        if not token:
            continue
        current.append(token)
        if token[-1] in ".!?;":
            # Avoid splitting on decimal numbers or common abbreviations.
            if _ABBREV_PATTERN.search(token):
                continue
            if re.match(r"^\d+\.$", token):
                continue
            sentences.append(" ".join(current))
            current = []

    if current:
        sentences.append(" ".join(current))
    return sentences


def _split_clauses(sentence: str) -> list[str]:
    """Split a long sentence on commas, colons, or dashes while preserving punctuation."""
    parts = re.split(r"(?<=[,:;—–])\s+", sentence)
    return [part.strip() for part in parts if part.strip()]


def _chunk_words_balanced(words: list[str], max_words: int) -> list[str]:
    """Divide a word list into evenly balanced chunks of at most max_words."""
    if not words:
        return []
    num_chunks = math.ceil(len(words) / max_words)
    base_size, remainder = divmod(len(words), num_chunks)
    chunks: list[str] = []
    start = 0
    for idx in range(num_chunks):
        size = base_size + (1 if idx < remainder else 0)
        chunks.append(" ".join(words[start : start + size]))
        start += size
    return chunks


class StoryboardPlanner:
    """Creates, validates, and rebalances duration-budgeted tutorial storyboards."""

    def __init__(self, llm: BaseLLMProvider, config: PipelineConfig) -> None:
        self.llm = llm
        self.config = config
        self.budgeter = DurationBudgeter(
            duration_config=config.duration,
            language=config.language,
            narration_mode=config.narration_mode,
        )

    def _build_scene_blueprint(
        self,
        analysis: PaperAnalysis,
    ) -> list[tuple[str, VisualType, float]]:
        """Design a 6-10 scene pedagogical arc with relative duration weights."""
        blueprint: list[tuple[str, VisualType, float]] = [
            ("scene_01", "title_card", 0.65),
            ("scene_02", "concept_diagram", 1.15),
            ("scene_03", "flowchart", 1.25),
            ("scene_04", "architecture", 1.35),
            ("scene_05", "math_derivation", 1.45),
            ("scene_06", "bar_chart", 1.15),
        ]
        # Add a dedicated limitations/insights scene when limitations exist or target >= 300s.
        if analysis.limitations or self.config.duration.target_sec >= 300.0:
            blueprint.append(("scene_07", "concept_diagram", 0.95))
            blueprint.append(("scene_08", "summary", 0.90))
        else:
            blueprint.append(("scene_07", "summary", 0.90))
        return blueprint

    def create_storyboard(self, analysis: PaperAnalysis) -> Storyboard:
        """Generate a multi-scene Storyboard enforced strictly within [min_sec, max_sec]."""
        raw_blueprint = self._build_scene_blueprint(analysis)
        weights = [weight for _, _, weight in raw_blueprint]
        allocated_secs = self.budgeter.allocate_scene_durations(len(raw_blueprint), weights=weights)

        prompt_blueprint = [
            (
                scene_id,
                visual_type,
                sec,
                self.budgeter.target_word_count(sec),
            )
            for (scene_id, visual_type, _), sec in zip(raw_blueprint, allocated_secs)
        ]

        system_prompt, user_prompt = build_storyboard_prompts(
            analysis=analysis,
            language=self.config.language,
            narration_mode=self.config.narration_mode,
            scene_blueprint=prompt_blueprint,
            target_total_sec=self.config.duration.target_sec,
            min_sec=self.config.duration.min_sec,
            max_sec=self.config.duration.max_sec,
        )

        try:
            storyboard = self.llm.generate_structured(
                prompt=user_prompt,
                response_model=Storyboard,
                system_prompt=system_prompt,
            )
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"Failed to create storyboard for '{analysis.title}': {exc}") from exc

        if not storyboard.scenes:
            raise DurationBudgetError("LLM returned a storyboard with zero scenes.")

        storyboard = self._normalize_storyboard(storyboard, analysis)

        # Validate estimated total duration against [min_sec, max_sec]; run up to 2 LLM passes.
        for _ in range(2):
            estimated_total = self._estimated_total_sec(storyboard)
            status = self.budgeter.check_bounds(estimated_total)
            if status == "ok":
                break
            storyboard, _ = self._adjust_storyboard_duration(
                storyboard=storyboard,
                current_durations={
                    s.scene_id: self.budgeter.estimate_duration_sec(s.narration_text)
                    for s in storyboard.scenes
                },
                status=status,
                use_llm=True,
            )

        # Deterministic safety net if LLM passes still left duration outside bounds.
        final_status = self.budgeter.check_bounds(self._estimated_total_sec(storyboard))
        if final_status != "ok":
            storyboard, _ = self._adjust_storyboard_duration(
                storyboard=storyboard,
                current_durations={
                    s.scene_id: self.budgeter.estimate_duration_sec(s.narration_text)
                    for s in storyboard.scenes
                },
                status=final_status,
                use_llm=False,
            )

        verified_total = self._estimated_total_sec(storyboard)
        if self.budgeter.check_bounds(verified_total) != "ok":
            raise DurationBudgetError(
                f"Unable to satisfy duration bounds [{self.config.duration.min_sec}s, "
                f"{self.config.duration.max_sec}s]; estimated total is {verified_total:.2f}s."
            )

        self._refresh_captions_and_targets(storyboard)
        return storyboard

    def rebalance_storyboard(
        self,
        storyboard: Storyboard,
        actual_durations: dict[str, float],
    ) -> tuple[Storyboard, list[str]]:
        """Rebalance storyboard scenes when actual measured audio/reading durations exit bounds.

        Args:
            storyboard: Current Storyboard instance.
            actual_durations: Mapping of scene_id -> measured narration duration (excluding padding).

        Returns:
            Tuple of (updated_storyboard, modified_scene_ids).
        """
        if not storyboard.scenes:
            raise DurationBudgetError("Cannot rebalance an empty storyboard.")

        updated = storyboard.model_copy(deep=True)
        padding = self.config.duration.scene_padding_sec

        resolved_durations: dict[str, float] = {}
        for scene in updated.scenes:
            dur = actual_durations.get(
                scene.scene_id,
                self.budgeter.estimate_duration_sec(scene.narration_text),
            )
            dur = max(0.1, float(dur))
            resolved_durations[scene.scene_id] = dur
            scene.actual_audio_duration_sec = round(dur, 3)
            scene.effective_duration_sec = round(dur + padding, 3)

        total_sec = round(sum(dur + padding for dur in resolved_durations.values()), 3)
        status = self.budgeter.check_bounds(total_sec)
        if status == "ok":
            return updated, []

        updated, modified_ids = self._adjust_storyboard_duration(
            storyboard=updated,
            current_durations=resolved_durations,
            status=status,
            use_llm=True,
        )

        # Project post-rebalance total duration using updated estimates for modified scenes.
        projected_durations: dict[str, float] = {}
        modified_set = set(modified_ids)
        for scene in updated.scenes:
            if scene.scene_id in modified_set:
                projected_durations[scene.scene_id] = self.budgeter.estimate_duration_sec(
                    scene.narration_text
                )
            else:
                projected_durations[scene.scene_id] = resolved_durations[scene.scene_id]

        projected_total = round(sum(d + padding for d in projected_durations.values()), 3)
        post_status = self.budgeter.check_bounds(projected_total)
        if post_status != "ok":
            updated, extra_modified = self._adjust_storyboard_duration(
                storyboard=updated,
                current_durations=projected_durations,
                status=post_status,
                use_llm=False,
            )
            for sid in extra_modified:
                if sid not in modified_set:
                    modified_ids.append(sid)
                    modified_set.add(sid)

        # Finalize fields on modified scenes (clear stale actual durations so callers re-synthesize).
        for scene in updated.scenes:
            scene.on_screen_captions = split_into_captions(scene.narration_text)
            if scene.scene_id in modified_set:
                est = self.budgeter.estimate_duration_sec(scene.narration_text)
                scene.target_duration_sec = round(max(1.0, est) + padding, 3)
                scene.actual_audio_duration_sec = None
                scene.effective_duration_sec = None

        return updated, modified_ids

    def _normalize_storyboard(
        self,
        storyboard: Storyboard,
        analysis: PaperAnalysis,
    ) -> Storyboard:
        """Ensure consistent metadata, scene IDs, indices, visual assets, and captions."""
        updated = storyboard.model_copy(deep=True)
        updated.paper_title = analysis.title.strip() or updated.paper_title
        updated.authors = list(analysis.authors) if analysis.authors else list(updated.authors)
        updated.language = self.config.language
        updated.narration_mode = self.config.narration_mode
        updated.target_duration_sec = self.config.duration.target_sec
        updated.min_duration_sec = self.config.duration.min_sec
        updated.max_duration_sec = self.config.duration.max_sec

        seen_ids: set[str] = set()
        for idx, scene in enumerate(updated.scenes):
            scene.index = idx
            candidate_id = scene.scene_id.strip() if scene.scene_id else f"scene_{idx + 1:02d}"
            if candidate_id in seen_ids:
                candidate_id = f"scene_{idx + 1:02d}"
            seen_ids.add(candidate_id)
            scene.scene_id = candidate_id

            # Enrich missing structured visuals from PaperAnalysis.
            if scene.visual_type == "flowchart" and scene.diagram is None:
                if analysis.flowchart_diagram.nodes:
                    scene.diagram = analysis.flowchart_diagram.model_copy(deep=True)
            elif scene.visual_type == "architecture" and scene.diagram is None:
                if analysis.architecture_diagram.nodes:
                    scene.diagram = analysis.architecture_diagram.model_copy(deep=True)
            elif scene.visual_type == "math_derivation" and not scene.equations:
                if analysis.key_equations:
                    scene.equations = [eq.model_copy(deep=True) for eq in analysis.key_equations]
            elif scene.visual_type == "bar_chart" and not scene.metrics:
                if analysis.benchmark_metrics:
                    scene.metrics = [m.model_copy(deep=True) for m in analysis.benchmark_metrics]

            if not scene.narration_text.strip():
                scene.narration_text = scene.title or analysis.one_line_hook

            scene.on_screen_captions = split_into_captions(scene.narration_text)

        self._refresh_captions_and_targets(updated)
        return updated

    def _estimated_total_sec(self, storyboard: Storyboard) -> float:
        padding = self.config.duration.scene_padding_sec
        return round(
            sum(self.budgeter.estimate_duration_sec(s.narration_text) + padding for s in storyboard.scenes),
            3,
        )

    def _refresh_captions_and_targets(self, storyboard: Storyboard) -> None:
        padding = self.config.duration.scene_padding_sec
        for scene in storyboard.scenes:
            scene.on_screen_captions = split_into_captions(scene.narration_text)
            est = self.budgeter.estimate_duration_sec(scene.narration_text)
            scene.target_duration_sec = round(max(1.0, est) + padding, 3)

    def _adjust_storyboard_duration(
        self,
        storyboard: Storyboard,
        current_durations: dict[str, float],
        status: str,
        use_llm: bool,
    ) -> tuple[Storyboard, list[str]]:
        """Select candidate scenes and expand or compress them toward the valid duration window."""
        updated = storyboard.model_copy(deep=True)
        padding = self.config.duration.scene_padding_sec
        total_sec = sum(current_durations[s.scene_id] + padding for s in updated.scenes)
        min_sec = self.config.duration.min_sec
        max_sec = self.config.duration.max_sec
        target_sec = self.config.duration.target_sec
        span = max(10.0, max_sec - min_sec)
        margin = min(25.0, span * 0.12)

        modified_ids: list[str] = []

        if status == "too_short":
            desired_total = min(target_sec, max(min_sec + margin, min_sec + 0.2 * span))
            desired_total = min(desired_total, max_sec - 1.0)
            needed_sec = max(1.0, desired_total - total_sec)

            # Prefer content-heavy body scenes sorted by shortest duration first.
            candidates = sorted(
                updated.scenes,
                key=lambda s: (
                    _EXPAND_PRIORITY.get(s.visual_type, 5),
                    current_durations[s.scene_id],
                ),
            )
            non_title = [s for s in candidates if s.visual_type != "title_card"]
            pool = non_title if non_title else candidates
            num_to_edit = min(len(pool), max(2, math.ceil(needed_sec / 25.0)))
            selected = pool[:num_to_edit]

            per_scene_add = needed_sec / len(selected)
            for scene in selected:
                cur_dur = current_durations[scene.scene_id]
                desired_dur = cur_dur + per_scene_add
                scale = desired_dur / max(cur_dur, 0.5)
                target_words = max(
                    self.budgeter.target_word_count(desired_dur),
                    math.ceil(max(1, scene.word_count) * scale),
                )
                new_text = self._rewrite_scene_narration(
                    scene=scene,
                    target_words=target_words,
                    desired_dur=desired_dur,
                    direction="expand",
                    paper_title=updated.paper_title,
                    use_llm=use_llm,
                )
                if new_text != scene.narration_text:
                    scene.narration_text = new_text
                    scene.on_screen_captions = split_into_captions(new_text)
                    modified_ids.append(scene.scene_id)

        elif status == "too_long":
            desired_total = max(target_sec, max_sec - margin)
            desired_total = max(desired_total, min_sec + 1.0)
            excess_sec = max(1.0, total_sec - desired_total)

            # Compute per-scene minimum duration so we never destroy a scene completely.
            min_scene_dur = min(
                8.0,
                max(2.0, (min_sec - len(updated.scenes) * padding) / max(1, len(updated.scenes)) * 0.4),
            )
            candidates = sorted(
                updated.scenes,
                key=lambda s: current_durations[s.scene_id],
                reverse=True,
            )
            trimmable = [s for s in candidates if current_durations[s.scene_id] > min_scene_dur + 1.0]
            if not trimmable:
                trimmable = candidates

            # Choose enough longest scenes whose combined slack covers excess_sec.
            selected: list[SceneSpec] = []
            slack_accum = 0.0
            for scene in trimmable:
                selected.append(scene)
                slack_accum += max(0.5, current_durations[scene.scene_id] - min_scene_dur)
                if slack_accum >= excess_sec and len(selected) >= min(2, len(trimmable)):
                    break

            total_slack = sum(max(0.5, current_durations[s.scene_id] - min_scene_dur) for s in selected)
            for scene in selected:
                cur_dur = current_durations[scene.scene_id]
                slack = max(0.5, cur_dur - min_scene_dur)
                trim_share = excess_sec * (slack / total_slack)
                desired_dur = max(min_scene_dur, cur_dur - trim_share)
                scale = desired_dur / max(cur_dur, 0.5)
                target_words = min(
                    self.budgeter.target_word_count(desired_dur),
                    max(5, math.floor(max(1, scene.word_count) * scale)),
                )
                target_words = max(5, target_words)
                new_text = self._rewrite_scene_narration(
                    scene=scene,
                    target_words=target_words,
                    desired_dur=desired_dur,
                    direction="compress",
                    paper_title=updated.paper_title,
                    use_llm=use_llm,
                )
                if new_text != scene.narration_text:
                    scene.narration_text = new_text
                    scene.on_screen_captions = split_into_captions(new_text)
                    modified_ids.append(scene.scene_id)

        return updated, modified_ids

    def _rewrite_scene_narration(
        self,
        scene: SceneSpec,
        target_words: int,
        desired_dur: float,
        direction: str,
        paper_title: str,
        use_llm: bool,
    ) -> str:
        """Expand or compress a single scene via LLM with deterministic fallback."""
        candidate_text: Optional[str] = None
        if use_llm:
            if direction == "expand":
                sys_prompt, user_prompt = build_expand_narration_prompts(
                    scene=scene,
                    target_words=target_words,
                    target_duration_sec=desired_dur,
                    language=self.config.language,
                    narration_mode=self.config.narration_mode,
                    paper_title=paper_title,
                )
            else:
                sys_prompt, user_prompt = build_compress_narration_prompts(
                    scene=scene,
                    target_words=target_words,
                    target_duration_sec=desired_dur,
                    language=self.config.language,
                    narration_mode=self.config.narration_mode,
                    paper_title=paper_title,
                )
            try:
                raw = self.llm.generate_text(
                    prompt=user_prompt,
                    system_prompt=sys_prompt,
                )
                cleaned = re.sub(r"\s+", " ", raw).strip().strip("`")
                if cleaned:
                    candidate_text = cleaned
            except Exception:
                candidate_text = None

        if direction == "expand":
            base = candidate_text if candidate_text and len(candidate_text.split()) > scene.word_count else scene.narration_text
            if len(base.split()) < int(target_words * 0.9):
                return self._deterministic_expand(
                    base_text=base,
                    scene=scene,
                    target_words=target_words,
                    language=self.config.language,
                    paper_title=paper_title,
                )
            return base

        # Compression branch.
        base = candidate_text if candidate_text and len(candidate_text.split()) < scene.word_count else scene.narration_text
        if len(base.split()) > int(target_words * 1.1) + 2:
            return self._deterministic_compress(base, target_words)
        return base

    @staticmethod
    def _deterministic_compress(text: str, target_words: int) -> str:
        """Cleanly trim text down to approximately target_words on sentence/word boundaries."""
        cleaned = re.sub(r"\s+", " ", text).strip()
        words = cleaned.split()
        if len(words) <= target_words:
            return cleaned

        sentences = _split_sentences(cleaned)
        kept: list[str] = []
        count = 0
        for sentence in sentences:
            s_words = sentence.split()
            if count + len(s_words) <= target_words:
                kept.append(sentence)
                count += len(s_words)
            else:
                break

        if kept and count >= max(5, int(target_words * 0.65)):
            return " ".join(kept)

        trimmed = " ".join(words[:target_words]).rstrip(",;:-—")
        if trimmed and trimmed[-1] not in ".!?":
            trimmed += "."
        return trimmed

    @staticmethod
    def _deterministic_expand(
        base_text: str,
        scene: SceneSpec,
        target_words: int,
        language: Language,
        paper_title: str,
    ) -> str:
        """Deterministically enrich scene narration using structured scene metadata."""
        parts = [base_text.strip()] if base_text.strip() else []
        extra_sentences: list[str] = []

        if language == "tr":
            for kp in scene.key_points:
                if kp.strip():
                    extra_sentences.append(
                        f"Bu aşamada özellikle {kp.strip()} noktası modelin kararlılığını ve başarımını doğrudan belirler."
                    )
            for eq in scene.equations:
                if eq.explanation.strip():
                    extra_sentences.append(
                        f"Matematiksel açıdan bakıldığında {eq.explanation.strip()} ifadesi sistemin temel davranışını özetler."
                    )
            if scene.visual_notes.strip():
                extra_sentences.append(
                    f"Görsel olarak incelediğimizde {scene.visual_notes.strip()} adımının bilgi akışını nasıl şekillendirdiğini net biçimde görebiliriz."
                )
            generic_pool = [
                f"{paper_title} çalışmasının {scene.title} bölümünde ele alınan bu mekanizma, klasik yaklaşımlara kıyasla hem hesaplama verimliliğini hem de temsili gücü anlamlı biçimde artırır.",
                "Her bir ara katmanın ürettiği temsiller bir sonraki aşamaya aktarılarak karmaşık örüntülerin adım adım ayrıştırılmasını sağlar.",
                "Bu sezgisel tasarım sayesinde model yalnızca ezber yapmak yerine farklı veri dağılımlarına daha güçlü biçimde genelleme yapabilir.",
                "Uygulama perspektifinden bakıldığında bu yapı ölçeklenebilir eğitim süreçleri için sade, modüler ve tutarlı bir temel sunar.",
            ]
        else:
            for kp in scene.key_points:
                if kp.strip():
                    extra_sentences.append(
                        f"In particular, focusing on {kp.strip()} plays a crucial role in stabilizing performance and clarity."
                    )
            for eq in scene.equations:
                if eq.explanation.strip():
                    extra_sentences.append(
                        f"From a mathematical perspective, {eq.explanation.strip()} captures the core mechanism driving this step."
                    )
            if scene.visual_notes.strip():
                extra_sentences.append(
                    f"Visually, observing {scene.visual_notes.strip()} helps build clear intuition for how information flows through the system."
                )
            generic_pool = [
                f"Within the {scene.title} stage of {paper_title}, this design improves both computational efficiency and representational power compared to earlier baselines.",
                "Each intermediate transformation refines the representation step by step so downstream components can focus on the most informative structure.",
                "Because the intuition aligns directly with the underlying formulation, the model generalizes more reliably across diverse evaluation regimes.",
                "From a practical standpoint, this modular structure keeps training clean, interpretable, and scalable as problem complexity grows.",
            ]

        extra_sentences.extend(generic_pool)
        idx = 0
        while len(" ".join(parts).split()) < target_words:
            parts.append(extra_sentences[idx % len(extra_sentences)])
            idx += 1
            if idx > 40:
                break

        return re.sub(r"\s+", " ", " ".join(parts)).strip()
