"""Markdown (.md) and plain text (.txt) paper loader."""

from __future__ import annotations

import re
from pathlib import Path

from paper2tutorial.exceptions import IngestionError
from paper2tutorial.ingestion.base import (
    BaseLoader,
    extract_latex_equations,
    parse_authors_string,
)
from paper2tutorial.models import PaperDocument, PaperSection

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_AUTHORS_LINE_RE = re.compile(
    r"^\s*(?:[*_]{0,2})authors?(?:[*_]{0,2})\s*[:\-]\s*(?:[*_]{0,2})(.+?)(?:[*_]{0,2})\s*$",
    re.IGNORECASE,
)
_TITLE_LINE_RE = re.compile(
    r"^\s*(?:[*_]{0,2})title(?:[*_]{0,2})\s*[:\-]\s*(?:[*_]{0,2})(.+?)(?:[*_]{0,2})\s*$",
    re.IGNORECASE,
)
_ABSTRACT_HEADING_RE = re.compile(r"^(?:0\.?\s*)?abstract\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_URL_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)


class TextLoader(BaseLoader):
    """Loader for local Markdown (``.md``, ``.markdown``) and plain text (``.txt``) papers."""

    SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown", ".txt"})

    def can_load(self, source: str | Path) -> bool:
        """Return True if the source path has a supported Markdown or text extension."""
        source_str = str(source).strip()
        if not source_str or _URL_SCHEME_RE.match(source_str):
            return False
        return Path(source_str).suffix.lower() in self.SUPPORTED_EXTENSIONS

    def load(self, source: str | Path) -> PaperDocument:
        """Load and parse a Markdown or plain text research paper.

        Extracts title, optional ``Authors:`` metadata, abstract, structured
        ``PaperSection`` list by Markdown headings, and LaTeX equations.
        """
        path = Path(source)
        if not path.exists():
            raise IngestionError(f"Text paper file not found: {path}")
        if not path.is_file():
            raise IngestionError(f"Paper path is not a file: {path}")
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise IngestionError(
                f"TextLoader does not support extension '{path.suffix}' for '{path}'."
            )

        try:
            raw_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                raw_text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise IngestionError(f"Failed to read text paper '{path}': {exc}") from exc
        except OSError as exc:
            raise IngestionError(f"Failed to read text paper '{path}': {exc}") from exc

        if not raw_text.strip():
            raise IngestionError(f"Paper file is empty: {path}")

        title, authors, abstract, sections = self._parse_markdown_structure(raw_text, path)
        equations = extract_latex_equations(raw_text)

        source_type = "markdown" if path.suffix.lower() in {".md", ".markdown"} else "text"
        return PaperDocument(
            title=title,
            authors=authors,
            abstract=abstract,
            sections=sections,
            equations=equations,
            source_type=source_type,
            source_ref=str(path.resolve()),
            raw_text=raw_text,
            metadata={
                "filename": path.name,
                "extension": path.suffix.lower(),
                "section_count": len(sections),
            },
        )

    def _parse_markdown_structure(
        self,
        raw_text: str,
        path: Path,
    ) -> tuple[str, list[str], str, list[PaperSection]]:
        """Parse title, authors, abstract, and sections from Markdown/text lines."""
        lines = raw_text.splitlines()
        title = ""
        authors: list[str] = []
        abstract = ""

        # Raw collected blocks: (heading, level, lines, is_title_block)
        blocks: list[tuple[str, int, list[str], bool]] = []
        current_heading: str | None = None
        current_level = 1
        current_lines: list[str] = []
        current_is_title = False
        preamble_lines: list[str] = []
        in_code_fence = False

        idx = 0
        while idx < len(lines):
            line = lines[idx]

            if _CODE_FENCE_RE.match(line):
                in_code_fence = not in_code_fence
                if current_heading is None:
                    preamble_lines.append(line)
                else:
                    current_lines.append(line)
                idx += 1
                continue

            if not in_code_fence:
                atx_match = _ATX_HEADING_RE.match(line)
                if atx_match:
                    level = len(atx_match.group(1))
                    heading_text = atx_match.group(2).strip()

                    if current_heading is not None:
                        blocks.append(
                            (current_heading, current_level, current_lines, current_is_title)
                        )
                    current_heading = heading_text
                    current_level = level
                    current_lines = []
                    if level == 1 and not title:
                        title = heading_text
                        current_is_title = True
                    else:
                        current_is_title = False
                    idx += 1
                    continue

                # Check Setext-style heading (line followed by === or ---)
                if (
                    idx + 1 < len(lines)
                    and line.strip()
                    and re.fullmatch(r"\s*={3,}\s*", lines[idx + 1])
                ):
                    heading_text = line.strip()
                    if current_heading is not None:
                        blocks.append(
                            (current_heading, current_level, current_lines, current_is_title)
                        )
                    current_heading = heading_text
                    current_level = 1
                    current_lines = []
                    if not title:
                        title = heading_text
                        current_is_title = True
                    else:
                        current_is_title = False
                    idx += 2
                    continue

            if current_heading is None:
                preamble_lines.append(line)
            else:
                current_lines.append(line)
            idx += 1

        if current_heading is not None:
            blocks.append((current_heading, current_level, current_lines, current_is_title))

        # Inspect preamble and title block for Title: / Authors: metadata lines
        def _extract_metadata_lines(block_lines: list[str]) -> list[str]:
            nonlocal title, authors
            remaining: list[str] = []
            for ln in block_lines:
                author_match = _AUTHORS_LINE_RE.match(ln)
                if author_match and not authors:
                    authors = parse_authors_string(author_match.group(1))
                    continue
                title_match = _TITLE_LINE_RE.match(ln)
                if title_match and not title:
                    title = title_match.group(1).strip()
                    continue
                remaining.append(ln)
            return remaining

        cleaned_preamble = _extract_metadata_lines(preamble_lines)
        sections: list[PaperSection] = []

        for heading, level, block_lines, is_title_block in blocks:
            cleaned_lines = _extract_metadata_lines(block_lines) if is_title_block else block_lines
            content = "\n".join(cleaned_lines).strip()

            if _ABSTRACT_HEADING_RE.match(heading) and not abstract:
                abstract = content

            # Skip title-only H1 wrapper if it has no body prose after metadata removal
            if is_title_block and not content:
                continue

            section_eqs = extract_latex_equations(content)
            sections.append(
                PaperSection(
                    heading=heading,
                    content=content,
                    level=level,
                    equations=section_eqs,
                )
            )

        # Handle plain text files without Markdown headings
        if not sections:
            body_text = "\n".join(cleaned_preamble).strip()
            if not title:
                first_line = next((ln.strip() for ln in cleaned_preamble if ln.strip()), "")
                if first_line and len(first_line) <= 180:
                    title = first_line
            if body_text:
                # Check for an inline "Abstract:" paragraph in plain text
                abs_match = re.search(
                    r"(?:^|\n)abstract\s*[:\n]\s*(.+?)(?:\n\s*\n|$)",
                    body_text,
                    re.IGNORECASE | re.DOTALL,
                )
                if abs_match and not abstract:
                    abstract = abs_match.group(1).strip()

                sections.append(
                    PaperSection(
                        heading="Main Content",
                        content=body_text,
                        level=1,
                        equations=extract_latex_equations(body_text),
                    )
                )

        if not title:
            title = path.stem.replace("_", " ").replace("-", " ").strip() or "Untitled Paper"

        if not abstract and sections:
            # Fallback: use the opening paragraph of the first non-empty section
            first_content = next((s.content for s in sections if s.content), "")
            if first_content:
                first_para = first_content.split("\n\n")[0].strip()
                abstract = first_para[:1000]

        return title, authors, abstract, sections
