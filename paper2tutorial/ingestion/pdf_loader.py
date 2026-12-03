"""PDF research paper loader powered by PyMuPDF (fitz)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from paper2tutorial.exceptions import IngestionError
from paper2tutorial.ingestion.base import (
    BaseLoader,
    extract_latex_equations,
    parse_authors_string,
)
from paper2tutorial.models import PaperDocument, PaperSection

_URL_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)

# Standard unnumbered academic section headings
_STANDARD_HEADINGS: frozenset[str] = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "preliminaries",
        "related work",
        "related works",
        "method",
        "methods",
        "methodology",
        "approach",
        "proposed method",
        "architecture",
        "model architecture",
        "model",
        "framework",
        "formulation",
        "algorithm",
        "implementation",
        "experiments",
        "experimental setup",
        "experimental results",
        "evaluation",
        "results",
        "results and discussion",
        "analysis",
        "ablation",
        "ablation study",
        "discussion",
        "limitations",
        "broader impact",
        "ethics statement",
        "conclusion",
        "conclusions",
        "concluding remarks",
        "future work",
        "acknowledgments",
        "acknowledgements",
        "references",
        "appendix",
    }
)

# Numbered headings like "1. Introduction", "2 Method", "2.1 Scaled Dot-Product Attention"
_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d+){0,3})\.?\s+(?P<title>[A-Z][A-Za-z0-9\s\-:,/&()]{1,90})$"
)

# Roman numeral or appendix headings like "I. INTRODUCTION", "A. Hyperparameters"
_ROMAN_OR_APPENDIX_HEADING_RE = re.compile(
    r"^(?P<num>(?:[IVX]{1,4}|[A-Z]))\.\s+(?P<title>[A-Z][A-Za-z0-9\s\-:,/&()]{2,80})$"
)

# Equation-like line heuristic for extracted PDF text
_MATH_UNICODE_RE = re.compile(r"[∑∫√≈≠≤≥∈∀∃∞∂∇×÷±·αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩℝℕℤ𝔼]")
_FUNC_EQ_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\s*\([^)]{1,60}\)\s*=")
_SYMBOL_EQ_RE = re.compile(r"(?:^|\s)[A-Za-z_\\][A-Za-z0-9_{}^\\()',\s]{0,35}=\s*.+")
_TRAILING_EQ_NUM_RE = re.compile(r"\(\d+(?:\.\d+)?\)\s*$")
_GENERIC_TITLE_RE = re.compile(
    r"^(?:untitled|document|microsoft\s+word|latex|arxiv|slide|paper\d*|.*\.pdf|.*\.tex)$",
    re.IGNORECASE,
)


class PDFLoader(BaseLoader):
    """Loader for local PDF research papers using PyMuPDF (``fitz``)."""

    def can_load(self, source: str | Path) -> bool:
        """Return True if the source appears to be a local ``.pdf`` file path."""
        source_str = str(source).strip()
        if not source_str or _URL_SCHEME_RE.match(source_str):
            return False
        return Path(source_str).suffix.lower() == ".pdf"

    def load(self, source: str | Path) -> PaperDocument:
        """Open and parse a PDF file into a structured ``PaperDocument``.

        Raises:
            IngestionError: If PyMuPDF is missing, the file is unreadable/corrupt,
                or no text can be extracted from the PDF.
        """
        path = Path(source)
        if not path.exists():
            raise IngestionError(f"PDF file not found: {path}")
        if not path.is_file():
            raise IngestionError(f"PDF path is not a file: {path}")

        try:
            import fitz  # type: ignore[import-untyped]
        except ImportError as exc:
            raise IngestionError(
                "PyMuPDF ('fitz') is required to load PDF papers. "
                "Install it with: pip install pymupdf"
            ) from exc

        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise IngestionError(f"Failed to open PDF '{path}': {exc}") from exc

        try:
            if len(doc) == 0:
                raise IngestionError(f"PDF '{path}' contains zero pages.")

            pdf_meta: dict[str, Any] = dict(doc.metadata or {})
            page_texts: list[str] = []
            for page in doc:
                page_texts.append(page.get_text("text") or "")

            raw_text = self._clean_extracted_text("\n\n".join(page_texts))
            if not raw_text.strip():
                raise IngestionError(
                    f"PDF '{path}' contains no extractable text (it may be a scanned image PDF)."
                )

            first_page_title, first_page_authors = self._extract_first_page_header(doc[0])
            title = self._resolve_title(pdf_meta, first_page_title, raw_text, path)
            authors = self._resolve_authors(pdf_meta, first_page_authors)
            page_count = len(doc)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(f"Failed to parse PDF content from '{path}': {exc}") from exc
        finally:
            doc.close()

        sections, abstract = self._split_sections(raw_text)
        equations = self._extract_pdf_equations(raw_text, sections)

        return PaperDocument(
            title=title,
            authors=authors,
            abstract=abstract,
            sections=sections,
            equations=equations,
            source_type="pdf",
            source_ref=str(path.resolve()),
            raw_text=raw_text,
            metadata={
                "filename": path.name,
                "page_count": page_count,
                "pdf_metadata": {
                    k: v for k, v in pdf_meta.items() if isinstance(v, str) and v.strip()
                },
            },
        )

    def _clean_extracted_text(self, text: str) -> str:
        """Normalize line endings and de-hyphenate wrapped words."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        # Rejoin hyphenated words split across line breaks (e.g., "atten-\ntion" -> "attention")
        normalized = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", normalized)
        # Collapse excessive blank lines
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    def _extract_first_page_header(self, first_page: Any) -> tuple[str, list[str]]:
        """Inspect font sizes on page 1 to infer title and author lines."""
        try:
            page_dict = first_page.get_text("dict")
        except (RuntimeError, ValueError, TypeError, AttributeError):
            return "", []

        span_lines: list[tuple[float, str]] = []
        for block in page_dict.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(s.get("text", "") for s in spans).strip()
                if not line_text:
                    continue
                max_size = max(float(s.get("size", 0.0)) for s in spans)
                span_lines.append((max_size, line_text))

        if not span_lines:
            return "", []

        # Consider lines from the top portion of the first page
        top_lines = span_lines[:20]
        largest_size = max(size for size, _ in top_lines)

        title_parts: list[str] = []
        title_end_idx = -1
        for idx, (size, text) in enumerate(top_lines):
            if size >= largest_size - 0.75:
                # Skip tiny page headers or arXiv stamps
                if re.match(r"^arXiv:\d+", text, re.IGNORECASE):
                    continue
                title_parts.append(text)
                title_end_idx = idx
            elif title_parts:
                break

        inferred_title = re.sub(r"\s+", " ", " ".join(title_parts)).strip()

        # Look immediately below the title for an Authors line or short author list
        inferred_authors: list[str] = []
        if title_end_idx >= 0:
            for _, text in top_lines[title_end_idx + 1 : title_end_idx + 5]:
                lower = text.lower().strip()
                if lower.startswith(("abstract", "1.", "1 ")):
                    break
                if lower.startswith(("author:", "authors:")):
                    raw_auth = text.split(":", 1)[1]
                    inferred_authors = parse_authors_string(raw_auth)
                    break
                # Heuristic: short line with capitalized names and commas / "and"
                if (
                    not inferred_authors
                    and 4 <= len(text) <= 140
                    and "@" not in text
                    and not re.search(r"\b(?:university|institute|department|laboratory|google|meta|openai)\b", lower)
                    and ("," in text or " and " in lower or len(text.split()) <= 5)
                ):
                    candidates = parse_authors_string(text)
                    if candidates and all(len(c.split()) <= 4 for c in candidates):
                        inferred_authors = candidates
                        break

        return inferred_title, inferred_authors

    def _resolve_title(
        self,
        pdf_meta: dict[str, Any],
        first_page_title: str,
        raw_text: str,
        path: Path,
    ) -> str:
        """Choose the most reliable paper title from metadata, page 1 font size, or filename."""
        meta_title = re.sub(r"\s+", " ", str(pdf_meta.get("title") or "")).strip()
        if meta_title and len(meta_title) >= 4 and not _GENERIC_TITLE_RE.match(meta_title):
            return meta_title
        if first_page_title and len(first_page_title) >= 4:
            return first_page_title
        for line in raw_text.splitlines():
            stripped = line.strip()
            if 4 <= len(stripped) <= 180:
                return stripped
        return path.stem.replace("_", " ").replace("-", " ").strip() or "Untitled Paper"

    def _resolve_authors(
        self,
        pdf_meta: dict[str, Any],
        first_page_authors: list[str],
    ) -> list[str]:
        """Resolve authors from PDF metadata or page 1 header."""
        meta_author = str(pdf_meta.get("author") or "").strip()
        if meta_author:
            parsed = parse_authors_string(meta_author)
            if parsed:
                return parsed
        return first_page_authors

    def _detect_heading(self, line: str) -> tuple[str, int] | None:
        """Return ``(heading_text, level)`` if a line looks like a paper section heading."""
        stripped = re.sub(r"\s+", " ", line).strip()
        if not stripped or len(stripped) > 100:
            return None
        # Exclude lines that clearly end like full prose sentences or contain URLs
        if stripped.endswith(".") and not re.match(r"^\d+\.", stripped):
            return None
        if "http://" in stripped or "https://" in stripped:
            return None

        # Check exact standard unnumbered headings (e.g., "Abstract", "Introduction", "Conclusion")
        normalized_lower = stripped.rstrip(":").lower()
        if normalized_lower in _STANDARD_HEADINGS:
            return stripped.rstrip(":"), 1

        # Check numbered headings (e.g., "1. Introduction", "2.1 Scaled Dot-Product Attention")
        num_match = _NUMBERED_HEADING_RE.match(stripped)
        if num_match:
            num_str = num_match.group("num")
            title_part = num_match.group("title").strip()
            # Reject likely years or measurement lines like "2024 Results..."
            first_num = int(num_str.split(".")[0])
            if first_num <= 30 and not title_part.endswith("."):
                level = min(len(num_str.split(".")), 4)
                return stripped, level

        # Check Roman numeral / Appendix headings (e.g., "II. RELATED WORK", "A. Proofs")
        roman_match = _ROMAN_OR_APPENDIX_HEADING_RE.match(stripped)
        if roman_match:
            title_part = roman_match.group("title").strip()
            if not title_part.endswith("."):
                return stripped, 1

        return None

    def _split_sections(self, raw_text: str) -> tuple[list[PaperSection], str]:
        """Split extracted PDF text into structured sections and extract the abstract."""
        lines = raw_text.splitlines()
        raw_sections: list[tuple[str, int, list[str]]] = []

        current_heading: str | None = None
        current_level = 1
        current_lines: list[str] = []
        preamble_lines: list[str] = []

        for line in lines:
            detected = self._detect_heading(line)
            if detected is not None:
                heading_text, level = detected
                if current_heading is not None:
                    raw_sections.append((current_heading, current_level, current_lines))
                current_heading = heading_text
                current_level = level
                current_lines = []
            else:
                if current_heading is None:
                    preamble_lines.append(line)
                else:
                    current_lines.append(line)

        if current_heading is not None:
            raw_sections.append((current_heading, current_level, current_lines))

        abstract = ""
        sections: list[PaperSection] = []

        for heading, level, body_lines in raw_sections:
            content = "\n".join(body_lines).strip()
            if re.match(r"^(?:0\.?\s*)?abstract\b", heading, re.IGNORECASE) and not abstract:
                abstract = content
            eqs = self._extract_equation_lines(content)
            sections.append(
                PaperSection(
                    heading=heading,
                    content=content,
                    level=level,
                    equations=eqs,
                )
            )

        if not sections:
            body = "\n".join(preamble_lines).strip() or raw_text
            sections.append(
                PaperSection(
                    heading="Main Content",
                    content=body,
                    level=1,
                    equations=self._extract_equation_lines(body),
                )
            )

        if not abstract:
            # Look for inline "Abstract." or "Abstract—" in raw text
            inline_abs = re.search(
                r"\bAbstract\s*[.:—\-]\s*(.+?)(?:\n\s*\n|$)",
                raw_text,
                re.IGNORECASE | re.DOTALL,
            )
            if inline_abs:
                abstract = re.sub(r"\s+", " ", inline_abs.group(1)).strip()
            else:
                first_body = next((s.content for s in sections if s.content), "")
                if first_body:
                    abstract = first_body.split("\n\n")[0].strip()[:1000]

        return sections, abstract

    def _extract_equation_lines(self, text: str) -> list[str]:
        """Extract both explicit LaTeX equations and display math lines from PDF text."""
        equations: list[str] = []
        seen: set[str] = set()

        def _add(eq: str) -> None:
            cleaned = re.sub(r"\s+", " ", eq).strip()
            if len(cleaned) < 3 or cleaned in seen:
                return
            seen.add(cleaned)
            equations.append(cleaned)

        for eq in extract_latex_equations(text):
            _add(eq)

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or len(stripped) < 5 or len(stripped) > 220:
                continue
            if "http://" in stripped or "https://" in stripped:
                continue
            if self._looks_like_equation_line(stripped):
                _add(stripped)

        return equations

    def _looks_like_equation_line(self, line: str) -> bool:
        """Heuristic to recognize display equation lines extracted from PDFs."""
        if "=" not in line and not _MATH_UNICODE_RE.search(line):
            return False

        # Reject typical long prose sentences
        words = re.findall(r"[A-Za-z]{3,}", line)
        if len(words) > 12 and not _TRAILING_EQ_NUM_RE.search(line):
            return False

        if _FUNC_EQ_RE.search(line):
            return True
        if _MATH_UNICODE_RE.search(line) and ("=" in line or "(" in line or len(words) <= 6):
            return True
        return bool("=" in line and (_TRAILING_EQ_NUM_RE.search(line) or any(op in line for op in ("/", "+", "*", "^", "_", "softmax", "log", "exp", "arg"))) and _SYMBOL_EQ_RE.search(line))

    def _extract_pdf_equations(
        self,
        raw_text: str,
        sections: list[PaperSection],
    ) -> list[str]:
        """Collect deduplicated document-wide equations across sections and raw text."""
        found: list[str] = []
        seen: set[str] = set()
        for sec in sections:
            for eq in sec.equations:
                if eq not in seen:
                    seen.add(eq)
                    found.append(eq)
        for eq in self._extract_equation_lines(raw_text):
            if eq not in seen:
                seen.add(eq)
                found.append(eq)
        return found
