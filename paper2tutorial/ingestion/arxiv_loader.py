"""arXiv paper loader fetching Atom XML metadata and caching downloaded PDFs."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

from paper2tutorial.exceptions import IngestionError
from paper2tutorial.ingestion.base import BaseLoader, parse_arxiv_id
from paper2tutorial.ingestion.pdf_loader import PDFLoader
from paper2tutorial.models import PaperDocument

_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


class ArxivLoader(BaseLoader):
    """Loader that fetches arXiv Atom XML metadata, caches the PDF, and parses via PDFLoader."""

    def __init__(
        self,
        cache_dir: str | Path = ".paper2tutorial_cache",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        self._client = client
        self._pdf_loader = PDFLoader()

    def can_load(self, source: str | Path) -> bool:
        """Return True if ``source`` is a recognized arXiv URL, ``arXiv:`` ref, or bare ID."""
        return parse_arxiv_id(source) is not None

    def cached_pdf_path(self, arxiv_id: str) -> Path:
        """Return the local cache path ``<cache_dir>/arxiv/<id>.pdf`` for an arXiv paper."""
        safe_id = arxiv_id.replace("/", "_")
        return self.cache_dir / "arxiv" / f"{safe_id}.pdf"

    def _http_get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        """Execute an HTTP GET request using the injected or default httpx client."""
        try:
            if self._client is not None:
                response = self._client.get(url, params=params)
            else:
                with httpx.Client(
                    timeout=self.timeout,
                    follow_redirects=True,
                    headers={"User-Agent": "paper2Tutorial/0.1.0 (+https://github.com/paper2Tutorial)"},
                ) as client:
                    response = client.get(url, params=params)
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            raise IngestionError(f"HTTP request to arXiv failed ({url}): {exc}") from exc

    def fetch_metadata(self, arxiv_id: str) -> dict[str, Any]:
        """Fetch and parse Atom XML metadata from the arXiv Export API."""
        response = self._http_get(_ARXIV_API_URL, params={"id_list": arxiv_id})

        try:
            root = ET.fromstring(response.text)
        except ET.ParseError as exc:
            raise IngestionError(
                f"Failed to parse Atom XML metadata for arXiv:{arxiv_id}: {exc}"
            ) from exc

        entry = root.find("atom:entry", _ATOM_NS)
        if entry is None:
            raise IngestionError(f"No arXiv entry found for ID '{arxiv_id}'.")

        title_el = entry.find("atom:title", _ATOM_NS)
        raw_title = (title_el.text or "") if title_el is not None else ""
        title = re.sub(r"\s+", " ", raw_title).strip()
        if not title or title.lower() == "error":
            raise IngestionError(f"arXiv API returned an invalid or missing entry for '{arxiv_id}'.")

        summary_el = entry.find("atom:summary", _ATOM_NS)
        abstract = re.sub(r"\s+", " ", (summary_el.text or "")).strip() if summary_el is not None else ""

        authors: list[str] = []
        for author_el in entry.findall("atom:author", _ATOM_NS):
            name_el = author_el.find("atom:name", _ATOM_NS)
            if name_el is not None and name_el.text:
                name = re.sub(r"\s+", " ", name_el.text).strip()
                if name:
                    authors.append(name)

        published_el = entry.find("atom:published", _ATOM_NS)
        updated_el = entry.find("atom:updated", _ATOM_NS)
        categories = [
            cat.attrib["term"]
            for cat in entry.findall("atom:category", _ATOM_NS)
            if "term" in cat.attrib
        ]

        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        for link_el in entry.findall("atom:link", _ATOM_NS):
            if link_el.attrib.get("title") == "pdf" or link_el.attrib.get("type") == "application/pdf":
                href = link_el.attrib.get("href", "").strip()
                if href:
                    pdf_url = href if href.endswith(".pdf") else f"{href}.pdf"
                    break

        return {
            "arxiv_id": arxiv_id,
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "published": (published_el.text or "").strip() if published_el is not None else "",
            "updated": (updated_el.text or "").strip() if updated_el is not None else "",
            "categories": categories,
            "pdf_url": pdf_url,
        }

    def download_pdf(self, arxiv_id: str, pdf_url: str | None = None) -> Path:
        """Download an arXiv PDF to cache, reusing any non-empty cached file."""
        target = self.cached_pdf_path(arxiv_id)
        if target.exists() and target.stat().st_size > 0:
            return target

        url = pdf_url or f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        response = self._http_get(url)
        content = response.content
        if not content:
            raise IngestionError(f"Downloaded empty PDF response for arXiv:{arxiv_id} from {url}.")

        # Guard against HTML error/rate-limit pages saved as .pdf
        prefix = content[:16].lstrip()
        if prefix.startswith((b"<html", b"<!DOCTYPE")):
            raise IngestionError(
                f"arXiv returned HTML instead of a PDF for '{arxiv_id}' ({url})."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def load(self, source: str | Path) -> PaperDocument:
        """Fetch metadata + PDF for an arXiv paper and return an enriched ``PaperDocument``."""
        arxiv_id = parse_arxiv_id(source)
        if not arxiv_id:
            raise IngestionError(f"Invalid arXiv identifier or URL: '{source}'.")

        meta = self.fetch_metadata(arxiv_id)
        pdf_path = self.download_pdf(arxiv_id, pdf_url=meta.get("pdf_url"))
        pdf_doc = self._pdf_loader.load(pdf_path)

        enriched_metadata = {
            **pdf_doc.metadata,
            "arxiv_id": arxiv_id,
            "pdf_path": str(pdf_path),
            "pdf_url": meta.get("pdf_url", ""),
            "published": meta.get("published", ""),
            "updated": meta.get("updated", ""),
            "categories": meta.get("categories", []),
        }

        return PaperDocument(
            title=meta["title"] or pdf_doc.title,
            authors=meta["authors"] or pdf_doc.authors,
            abstract=meta["abstract"] or pdf_doc.abstract,
            sections=pdf_doc.sections,
            equations=pdf_doc.equations,
            source_type="arxiv",
            source_ref=str(source).strip(),
            raw_text=pdf_doc.raw_text,
            metadata=enriched_metadata,
        )
