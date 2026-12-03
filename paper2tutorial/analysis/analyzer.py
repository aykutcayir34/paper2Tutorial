"""PaperAnalyzer: transforms a normalized PaperDocument into a pedagogical PaperAnalysis."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from paper2tutorial.analysis.prompts import build_analysis_prompts
from paper2tutorial.exceptions import LLMError
from paper2tutorial.models import (
    ArchitectureDiagramSpec,
    ArchitectureEdge,
    ArchitectureNode,
    Language,
    MathStep,
    PaperAnalysis,
    PaperDocument,
    PaperSection,
)

if TYPE_CHECKING:
    from paper2tutorial.llm import BaseLLMProvider

_HIGH_PRIORITY_SECTION_PATTERNS = (
    r"\bintro",
    r"\bmethod",
    r"\bapproach",
    r"\bmodel",
    r"\barchitect",
    r"\balgorithm",
    r"\bformulat",
    r"\bframework",
    r"\bexperiment",
    r"\bresult",
    r"\bevaluat",
    r"\bconclu",
    r"\blimitation",
    r"\bdiscussion",
    r"\boverview",
)


def _section_priority(section: PaperSection, idx: int, total: int) -> tuple[int, int]:
    """Return a sort key prioritizing key technical/summary sections over appendices."""
    heading_lower = section.heading.lower()
    if any(re.search(pat, heading_lower) for pat in _HIGH_PRIORITY_SECTION_PATTERNS):
        return (0, idx)
    if re.search(r"\b(appendix|reference|acknowledg|ethic|broader impact)", heading_lower):
        return (2, idx)
    # Earlier sections (e.g. background/setup) get medium priority.
    return (1, idx)


class PaperAnalyzer:
    """Analyzes an ingested AI research paper using an LLM provider."""

    def __init__(self, llm: BaseLLMProvider, max_input_chars: int = 28_000) -> None:
        self.llm = llm
        self.max_input_chars = max(4_000, max_input_chars)

    def build_paper_digest(self, paper: PaperDocument) -> str:
        """Build an intelligently truncated digest preserving key paper metadata, equations, and sections."""
        parts: list[str] = []
        parts.append(f"Title: {paper.title.strip() or 'Untitled Paper'}")
        if paper.authors:
            parts.append(f"Authors: {', '.join(paper.authors[:12])}")
        if paper.abstract.strip():
            parts.append(f"Abstract:\n{paper.abstract.strip()[:2500]}")

        if paper.sections:
            outline = "\n".join(
                f"  {'#' * max(1, min(4, sec.level))} {sec.heading.strip()}"
                for sec in paper.sections[:30]
                if sec.heading.strip()
            )
            if outline:
                parts.append(f"Section Outline:\n{outline}")

        all_equations: list[str] = []
        seen_eq: set[str] = set()
        for eq in list(paper.equations) + [
            eq for sec in paper.sections for eq in sec.equations
        ]:
            cleaned = eq.strip()
            if cleaned and cleaned not in seen_eq:
                seen_eq.add(cleaned)
                all_equations.append(cleaned)
        if all_equations:
            eq_block = "\n".join(f"  [{i + 1}] {eq}" for i, eq in enumerate(all_equations[:25]))
            parts.append(f"Extracted Equations:\n{eq_block}")

        header_text = "\n\n".join(parts)
        remaining_budget = self.max_input_chars - len(header_text) - 200

        if remaining_budget <= 500:
            return header_text[: self.max_input_chars]

        body_chunks: list[str] = []
        if paper.sections:
            indexed_sections = list(enumerate(paper.sections))
            prioritized = sorted(
                indexed_sections,
                key=lambda item: _section_priority(item[1], item[0], len(indexed_sections)),
            )
            # Allocate character budget across prioritized sections, then emit in original order.
            selected_contents: dict[int, str] = {}
            used = 0
            per_section_cap = max(900, remaining_budget // max(1, min(len(prioritized), 8)))
            for idx, sec in prioritized:
                if used >= remaining_budget:
                    break
                content = sec.content.strip()
                if not content:
                    continue
                allowance = min(per_section_cap, remaining_budget - used)
                if allowance < 120:
                    break
                if len(content) > allowance:
                    snippet = content[: allowance - 24].rstrip() + "\n[... truncated ...]"
                else:
                    snippet = content
                block = f"## {sec.heading.strip() or f'Section {idx + 1}'}\n{snippet}"
                selected_contents[idx] = block
                used += len(block) + 2

            for idx in sorted(selected_contents):
                body_chunks.append(selected_contents[idx])
        elif paper.raw_text.strip():
            raw = paper.raw_text.strip()
            if len(raw) > remaining_budget:
                # Keep beginning (intro/method) and tail (results/conclusion).
                head_len = int(remaining_budget * 0.72)
                tail_len = max(0, remaining_budget - head_len - 40)
                body_chunks.append(
                    raw[:head_len].rstrip()
                    + "\n\n[... middle truncated ...]\n\n"
                    + raw[-tail_len:].lstrip()
                )
            else:
                body_chunks.append(raw)

        if body_chunks:
            return f"{header_text}\n\n=== KEY SECTIONS ===\n\n" + "\n\n".join(body_chunks)
        return header_text

    def analyze(self, paper: PaperDocument, language: Language = "tr") -> PaperAnalysis:
        """Analyze a PaperDocument via LLM and enrich any omitted fields from source metadata."""
        digest = self.build_paper_digest(paper)
        system_prompt, user_prompt = build_analysis_prompts(digest, language=language)

        try:
            analysis = self.llm.generate_structured(
                prompt=user_prompt,
                response_model=PaperAnalysis,
                system_prompt=system_prompt,
            )
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"Failed to analyze paper '{paper.title}': {exc}") from exc

        return self._enrich_analysis(analysis, paper, language=language)

    def _enrich_analysis(
        self,
        analysis: PaperAnalysis,
        paper: PaperDocument,
        language: Language,
    ) -> PaperAnalysis:
        """Fill missing fields from source PaperDocument and sanitize graph references."""
        updated = analysis.model_copy(deep=True)

        if not updated.title.strip():
            updated.title = paper.title.strip() or "Untitled Paper"

        if not updated.authors and paper.authors:
            updated.authors = list(paper.authors)

        if not updated.one_line_hook.strip():
            updated.one_line_hook = (
                f"{updated.title}: temel fikir ve mimari yaklaşım."
                if language == "tr"
                else f"How {updated.title} rethinks the core AI problem."
            )

        if not updated.problem_statement.strip():
            updated.problem_statement = (
                paper.abstract.strip()[:400]
                or (
                    "Mevcut yaklaşımlardaki doğruluk ve verimlilik darboğazlarını aşmak."
                    if language == "tr"
                    else "Overcoming efficiency and accuracy bottlenecks in prior methods."
                )
            )

        if not updated.core_intuition.strip():
            updated.core_intuition = (
                paper.abstract.strip()[:400] or updated.problem_statement
            )

        if not updated.methodology_steps:
            section_steps = [
                sec.heading.strip()
                for sec in paper.sections[:6]
                if sec.heading.strip()
            ]
            if section_steps:
                updated.methodology_steps = section_steps
            else:
                updated.methodology_steps = (
                    ["Girdi temsili", "Çekirdek modelleme", "Eğitim hedefi", "Değerlendirme"]
                    if language == "tr"
                    else ["Input representation", "Core modeling", "Training objective", "Evaluation"]
                )

        if not updated.key_equations:
            source_eqs = list(paper.equations) + [
                eq for sec in paper.sections for eq in sec.equations
            ]
            deduped: list[str] = []
            for eq in source_eqs:
                cleaned = eq.strip()
                if cleaned and cleaned not in deduped:
                    deduped.append(cleaned)
            for idx, eq in enumerate(deduped[:4], start=1):
                updated.key_equations.append(
                    MathStep(
                        latex=eq,
                        plain_text=eq,
                        explanation=(
                            f"Makaledeki {idx}. temel matematiksel ifade."
                            if language == "tr"
                            else f"Core mathematical formulation #{idx} from the paper."
                        ),
                    )
                )

        updated.flowchart_diagram = self._sanitize_or_build_diagram(
            updated.flowchart_diagram,
            fallback_title="Yöntem Akış Şeması" if language == "tr" else "Method Flowchart",
            steps=updated.methodology_steps,
            layout="horizontal",
        )
        updated.architecture_diagram = self._sanitize_or_build_diagram(
            updated.architecture_diagram,
            fallback_title="Model Mimarisi" if language == "tr" else "Model Architecture",
            steps=updated.methodology_steps,
            layout="layered",
        )

        if not updated.key_takeaways:
            updated.key_takeaways = [updated.one_line_hook, updated.core_intuition[:180]]

        return updated

    @staticmethod
    def _sanitize_or_build_diagram(
        diagram: ArchitectureDiagramSpec,
        fallback_title: str,
        steps: list[str],
        layout: str,
    ) -> ArchitectureDiagramSpec:
        """Ensure diagram nodes, edges, and highlight_sequence are internally consistent."""
        if diagram.nodes:
            node_ids = {node.id for node in diagram.nodes}
            valid_edges = [
                edge
                for edge in diagram.edges
                if edge.source in node_ids and edge.target in node_ids and edge.source != edge.target
            ]
            valid_highlights = [nid for nid in diagram.highlight_sequence if nid in node_ids]
            if not valid_highlights:
                valid_highlights = [node.id for node in diagram.nodes]
            return ArchitectureDiagramSpec(
                title=diagram.title.strip() or fallback_title,
                layout=diagram.layout,
                nodes=diagram.nodes,
                edges=valid_edges,
                highlight_sequence=valid_highlights,
            )

        # Synthesize a clean fallback diagram from methodology steps.
        usable_steps = steps[:5] if steps else ["Input", "Encoder", "Core Module", "Output"]
        nodes: list[ArchitectureNode] = []
        edges: list[ArchitectureEdge] = []
        for idx, step in enumerate(usable_steps):
            if idx == 0:
                category = "input"
            elif idx == len(usable_steps) - 1:
                category = "output"
            elif idx == len(usable_steps) // 2:
                category = "model"
            else:
                category = "process"
            label = step[:38].strip() or f"Step {idx + 1}"
            node_id = f"n{idx + 1}"
            nodes.append(
                ArchitectureNode(
                    id=node_id,
                    label=label,
                    category=category,
                    layer=idx,
                )
            )
            if idx > 0:
                edges.append(ArchitectureEdge(source=f"n{idx}", target=node_id))

        return ArchitectureDiagramSpec(
            title=fallback_title,
            layout="layered" if layout == "layered" else "horizontal",
            nodes=nodes,
            edges=edges,
            highlight_sequence=[node.id for node in nodes],
        )
