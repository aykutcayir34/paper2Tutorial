"""Base paper ingestion interfaces, arXiv ID parsing, and unified loader dispatch."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

from paper2tutorial.exceptions import IngestionError
from paper2tutorial.models import PaperDocument

# Modern arXiv identifier: YYMM.NNNN or YYMM.NNNNN with optional version vN
_MODERN_ARXIV_ID_RE = re.compile(r"^(?P<id>\d{4}\.\d{4,5}(?:v\d+)?)$")

# Legacy arXiv identifier: archive[.subject]/YYMMNNN with optional version vN
_LEGACY_ARXIV_ID_RE = re.compile(r"^(?P<id>[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)$")

# arXiv URL patterns (abs, pdf, html, src)
_ARXIV_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html|src)/(?P<raw>[^\s?#]+?)/?(?:[?#].*)?$",
    re.IGNORECASE,
)

# arXiv:<id> prefix pattern
_ARXIV_PREFIX_RE = re.compile(r"^arxiv\s*:\s*(?P<raw>.+)$", re.IGNORECASE)

# Equation extraction patterns
_DISPLAY_DOLLAR_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_DISPLAY_BRACKET_RE = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_DISPLAY_ENV_RE = re.compile(
    r"\\begin\{(?:equation|align|gather|multline)\*?\}(.+?)\\end\{(?:equation|align|gather|multline)\*?\}",
    re.DOTALL,
)
_INLINE_DOLLAR_RE = re.compile(r"(?<!\$)\$(?!\$)([^\$\n]{2,200}?)(?<!\$)\$(?!\$)")
_MATH_INDICATOR_RE = re.compile(r"(\\[a-zA-Z]+|[=^_<>±×÷∑∫√≈≠≤≥∈∀∃∞∂∇]|\b[a-zA-Z]\s*\()")


class BaseLoader(ABC):
    """Abstract base class for loading research papers into a normalized PaperDocument."""

    @abstractmethod
    def can_load(self, source: str | Path) -> bool:
        """Return True if this loader can handle the given source."""

    @abstractmethod
    def load(self, source: str | Path) -> PaperDocument:
        """Load and parse the paper source into a PaperDocument."""


def parse_arxiv_id(source: str | Path) -> str | None:
    """Extract a normalized arXiv identifier from a URL, `arXiv:` string, or bare ID.

    Supported formats include:
    - ``https://arxiv.org/abs/1706.03762``
    - ``https://arxiv.org/pdf/1706.03762.pdf``
    - ``https://arxiv.org/pdf/1706.03762v5.pdf``
    - ``arXiv:1706.03762v5``
    - ``1706.03762`` / ``2301.07041v2``
    - Legacy IDs with URL or ``arXiv:`` prefix (e.g. ``arXiv:cs/0102003``)

    Returns:
        Normalized arXiv ID string (without ``.pdf`` or ``arXiv:`` prefix), or ``None``
        if the source is not recognized as an arXiv identifier.
    """
    text = str(source).strip()
    if not text:
        return None

    # 1. URL match (https://arxiv.org/abs/..., https://arxiv.org/pdf/....pdf, etc.)
    url_match = _ARXIV_URL_RE.match(text)
    if url_match:
        candidate = url_match.group("raw").strip()
        if candidate.lower().endswith(".pdf"):
            candidate = candidate[:-4]
        if _MODERN_ARXIV_ID_RE.match(candidate) or _LEGACY_ARXIV_ID_RE.match(candidate):
            return candidate
        return None

    # 2. Explicit arXiv: prefix
    prefix_match = _ARXIV_PREFIX_RE.match(text)
    if prefix_match:
        candidate = prefix_match.group("raw").strip()
        if candidate.lower().endswith(".pdf"):
            candidate = candidate[:-4]
        if _MODERN_ARXIV_ID_RE.match(candidate) or _LEGACY_ARXIV_ID_RE.match(candidate):
            return candidate
        return None

    # 3. Bare modern arXiv ID (YYMM.NNNN or YYMM.NNNNN with optional vN)
    bare_match = _MODERN_ARXIV_ID_RE.match(text)
    if bare_match:
        return bare_match.group("id")

    return None


def extract_latex_equations(text: str) -> list[str]:
    """Extract deduplicated LaTeX equations from Markdown/text content.

    Captures ``$$...$$``, ``\\[...\\]``, LaTeX equation environments, and math-like
    inline ``$...$`` expressions while ignoring currency values like ``$100``.
    """
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_eq: str) -> None:
        cleaned = re.sub(r"\s+", " ", raw_eq.strip())
        if len(cleaned) < 2:
            return
        if cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    # First extract display equations and mask them out so inline regex doesn't double-match
    masked = text
    for pattern in (_DISPLAY_DOLLAR_RE, _DISPLAY_BRACKET_RE, _DISPLAY_ENV_RE):
        for match in pattern.finditer(masked):
            _add(match.group(1))
        masked = pattern.sub(" ", masked)

    # Extract meaningful inline math ($...$)
    for match in _INLINE_DOLLAR_RE.finditer(masked):
        expr = match.group(1).strip()
        if not expr:
            continue
        # Filter out currency or plain numeric ranges like "$100" or "$5.50"
        if re.fullmatch(r"[\d,.\s]+(?:[kKmMbB%])?", expr):
            continue
        if _MATH_INDICATOR_RE.search(expr):
            _add(expr)

    return found


def parse_authors_string(raw: str) -> list[str]:
    """Split an author metadata string into a clean list of author names."""
    cleaned = re.sub(r"[*_`]", "", raw).strip()
    if not cleaned:
        return []
    # Split on semicolons, " and ", or commas
    parts = re.split(r"\s*;\s*|\s+and\s+|\s*,\s*", cleaned)
    authors = [re.sub(r"\s+", " ", p).strip() for p in parts]
    return [a for a in authors if a and len(a) > 1]


def load_paper(
    source: str | Path,
    cache_dir: str | Path = ".paper2tutorial_cache",
) -> PaperDocument:
    """Load an AI research paper from a local PDF/Markdown/TXT file or arXiv reference.

    Args:
        source: Local file path (``.pdf``, ``.md``, ``.txt``) or arXiv URL/ID.
        cache_dir: Directory used for caching downloaded arXiv PDFs.

    Returns:
        Normalized ``PaperDocument`` instance.

    Raises:
        IngestionError: If the source cannot be resolved, read, or parsed.
    """
    if source is None or not str(source).strip():
        raise IngestionError("Paper source cannot be empty.")

    from paper2tutorial.ingestion.arxiv_loader import ArxivLoader
    from paper2tutorial.ingestion.pdf_loader import PDFLoader
    from paper2tutorial.ingestion.text_loader import TextLoader

    source_str = str(source).strip()
    path_candidate = Path(source_str)

    text_loader = TextLoader()
    pdf_loader = PDFLoader()
    arxiv_loader = ArxivLoader(cache_dir=cache_dir)

    # Prefer local existing files first to avoid ambiguity
    if path_candidate.exists():
        if path_candidate.is_dir():
            raise IngestionError(f"Paper source is a directory, not a file: {source_str}")
        if pdf_loader.can_load(path_candidate):
            return pdf_loader.load(path_candidate)
        if text_loader.can_load(path_candidate):
            return text_loader.load(path_candidate)
        raise IngestionError(
            f"Unsupported local file extension '{path_candidate.suffix}' for '{source_str}'. "
            "Supported formats: .pdf, .md, .markdown, .txt, or an arXiv ID/URL."
        )

    # Check arXiv URL or ID
    if arxiv_loader.can_load(source_str):
        return arxiv_loader.load(source_str)

    # Provide a clear missing-file error if it matches a known local file extension
    if pdf_loader.can_load(source_str) or text_loader.can_load(source_str):
        raise IngestionError(f"Paper file not found: {source_str}")

    raise IngestionError(
        f"Unsupported or missing paper source: '{source_str}'. "
        "Provide an existing .pdf/.md/.txt file path or a valid arXiv ID/URL."
    )
