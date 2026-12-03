"""Unit tests for paper2tutorial.ingestion loaders and arXiv parsing."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from paper2tutorial.exceptions import IngestionError
from paper2tutorial.ingestion import (
    ArxivLoader,
    PDFLoader,
    TextLoader,
    load_paper,
    parse_arxiv_id,
)


def _create_sample_pdf_bytes(
    title: str = "Attention Is All You Need",
    authors: str = "Ashish Vaswani, Noam Shazeer",
) -> bytes:
    """Programmatically create a small, valid multi-section PDF using PyMuPDF (fitz)."""
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.set_metadata({"title": "", "author": ""})

    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), title, fontsize=20)
    page.insert_text((72, 102), f"Authors: {authors}", fontsize=11)
    page.insert_text((72, 138), "Abstract", fontsize=14)
    page.insert_text(
        (72, 158),
        "We propose a simple network architecture based solely on attention mechanisms.",
        fontsize=10,
    )
    page.insert_text((72, 198), "1. Introduction", fontsize=14)
    page.insert_text(
        (72, 218),
        "Recurrent models factor computation sequentially along input and output positions.",
        fontsize=10,
    )
    page.insert_text((72, 258), "2. Method", fontsize=14)
    page.insert_text(
        (72, 278),
        "We compute scaled dot-product attention across queries, keys, and values:",
        fontsize=10,
    )
    page.insert_text(
        (72, 298),
        "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V  (1)",
        fontsize=10,
    )
    page.insert_text((72, 338), "3. Results", fontsize=14)
    page.insert_text(
        (72, 358),
        "Our model achieves 28.4 BLEU on WMT 2014 English-to-German translation.",
        fontsize=10,
    )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# parse_arxiv_id tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://arxiv.org/abs/1706.03762", "1706.03762"),
        ("http://arxiv.org/abs/1706.03762v5", "1706.03762v5"),
        ("https://arxiv.org/pdf/1706.03762.pdf", "1706.03762"),
        ("https://arxiv.org/pdf/1706.03762v5.pdf", "1706.03762v5"),
        ("https://export.arxiv.org/abs/2301.07041v2?context=cs", "2301.07041v2"),
        ("arxiv.org/pdf/2301.07041.pdf", "2301.07041"),
        ("arXiv:1706.03762v5", "1706.03762v5"),
        ("ARXIV:2301.07041", "2301.07041"),
        ("1706.03762", "1706.03762"),
        ("2301.07041v2", "2301.07041v2"),
        ("arXiv:cs/0102003", "cs/0102003"),
        ("https://arxiv.org/abs/hep-th/9901001v2", "hep-th/9901001v2"),
    ],
)
def test_parse_arxiv_id_valid(raw: str, expected: str) -> None:
    assert parse_arxiv_id(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "paper.pdf",
        "/tmp/1706.03762.pdf",
        "1706.03762.pdf",
        "https://example.com/abs/1706.03762",
        "12345",
        "2024.12",
        "notes/paper.md",
    ],
)
def test_parse_arxiv_id_invalid(raw: str) -> None:
    assert parse_arxiv_id(raw) is None


# ---------------------------------------------------------------------------
# TextLoader tests
# ---------------------------------------------------------------------------


def test_text_loader_markdown_structure_and_equations(tmp_path: Path) -> None:
    md_file = tmp_path / "transformer_notes.md"
    md_file.write_text(
        """# Scaling Sparse Attention

Authors: Ada Lovelace, Alan Turing and Grace Hopper

## Abstract
We introduce a sparse attention architecture costing less than $100 to train on small benchmarks.

## 1. Method
The attention score is computed via:

$$
\\mathrm{Attention}(Q, K, V) = \\mathrm{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V
$$

We also regularize with inline loss $\\mathcal{L} = -\\log p(y \\mid x)$ and bracketed display math:

\\[
y_i = \\sum_{j \\in S_i} \\alpha_{ij} v_j
\\]

```python
# This comment inside a code fence is NOT a Markdown heading
x = 1 + 2
```

### 1.1 Complexity
Memory drops from $O(n^2)$ to $O(n \\log n)$.
""",
        encoding="utf-8",
    )

    loader = TextLoader()
    assert loader.can_load(md_file)
    assert not loader.can_load("https://arxiv.org/abs/1706.03762")

    doc = loader.load(md_file)
    assert doc.source_type == "markdown"
    assert doc.title == "Scaling Sparse Attention"
    assert doc.authors == ["Ada Lovelace", "Alan Turing", "Grace Hopper"]
    assert "sparse attention architecture" in doc.abstract

    headings = [s.heading for s in doc.sections]
    assert "Abstract" in headings
    assert "1. Method" in headings
    assert "1.1 Complexity" in headings
    assert not any("NOT a Markdown heading" in h for h in headings)

    # Equations extracted, currency "$100" excluded
    assert len(doc.equations) >= 3
    assert any("QK^T" in eq for eq in doc.equations)
    assert any("\\alpha_{ij}" in eq for eq in doc.equations)
    assert all("100" != eq.strip() for eq in doc.equations)
    assert doc.word_count > 20


def test_text_loader_plain_txt_and_errors(tmp_path: Path) -> None:
    txt_file = tmp_path / "plain_paper.txt"
    txt_file.write_text(
        "Title: Minimal Diffusion Models\n"
        "Authors: Jane Doe, John Smith\n\n"
        "Abstract: Diffusion models iteratively denoise latent representations.\n\n"
        "Forward noise follows $x_t = \\sqrt{\\alpha_t} x_0 + \\sqrt{1 - \\alpha_t} \\epsilon$.\n",
        encoding="utf-8",
    )

    loader = TextLoader()
    doc = loader.load(txt_file)
    assert doc.source_type == "text"
    assert doc.title == "Minimal Diffusion Models"
    assert doc.authors == ["Jane Doe", "John Smith"]
    assert "iteratively denoise" in doc.abstract
    assert len(doc.sections) == 1
    assert len(doc.equations) == 1

    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n\t ", encoding="utf-8")
    with pytest.raises(IngestionError, match="empty"):
        loader.load(empty_file)

    with pytest.raises(IngestionError, match="not found"):
        loader.load(tmp_path / "missing.md")


# ---------------------------------------------------------------------------
# PDFLoader tests
# ---------------------------------------------------------------------------


def test_pdf_loader_parses_real_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_paper.pdf"
    pdf_path.write_bytes(_create_sample_pdf_bytes())

    loader = PDFLoader()
    assert loader.can_load(pdf_path)
    assert not loader.can_load("https://arxiv.org/pdf/1706.03762.pdf")

    doc = loader.load(pdf_path)
    assert doc.source_type == "pdf"
    assert doc.title == "Attention Is All You Need"
    assert doc.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert "attention mechanisms" in doc.abstract
    assert doc.metadata["page_count"] == 1

    headings = [s.heading for s in doc.sections]
    assert "Abstract" in headings
    assert "1. Introduction" in headings
    assert "2. Method" in headings
    assert "3. Results" in headings
    assert any("Attention(Q, K, V)" in eq for eq in doc.equations)


def test_pdf_loader_errors_on_corrupt_or_missing(tmp_path: Path) -> None:
    pytest.importorskip("fitz")
    loader = PDFLoader()

    with pytest.raises(IngestionError, match="not found"):
        loader.load(tmp_path / "nonexistent.pdf")

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a real pdf binary stream")
    with pytest.raises(IngestionError, match="Failed to open PDF"):
        loader.load(corrupt)


# ---------------------------------------------------------------------------
# ArxivLoader tests (mocked HTTP)
# ---------------------------------------------------------------------------


SAMPLE_ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v5</id>
    <published>2017-06-12T17:57:34Z</published>
    <updated>2017-12-06T00:00:00Z</updated>
    <title>Attention Is All
      You Need</title>
    <summary>The dominant sequence transduction models are based on complex recurrent or
      convolutional neural networks.</summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <link title="pdf" href="https://arxiv.org/pdf/1706.03762v5" rel="related" type="application/pdf"/>
    <category term="cs.CL"/>
    <category term="cs.LG"/>
  </entry>
</feed>
"""


def test_arxiv_loader_fetches_enriches_and_caches_pdf(tmp_path: Path) -> None:
    pdf_bytes = _create_sample_pdf_bytes(title="Local PDF Fallback Title")
    request_counts = {"api": 0, "pdf": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "export.arxiv.org/api/query" in str(request.url):
            request_counts["api"] += 1
            return httpx.Response(200, text=SAMPLE_ATOM_XML)
        if "arxiv.org/pdf/" in str(request.url):
            request_counts["pdf"] += 1
            return httpx.Response(200, content=pdf_bytes)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    loader = ArxivLoader(cache_dir=tmp_path / "cache", client=client)

    assert loader.can_load("https://arxiv.org/abs/1706.03762v5")
    assert loader.can_load("1706.03762v5")

    doc = loader.load("https://arxiv.org/abs/1706.03762v5")
    assert doc.source_type == "arxiv"
    assert doc.title == "Attention Is All You Need"
    assert doc.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert "dominant sequence transduction models" in doc.abstract
    assert doc.metadata["arxiv_id"] == "1706.03762v5"
    assert "cs.CL" in doc.metadata["categories"]

    cached_pdf = tmp_path / "cache" / "arxiv" / "1706.03762v5.pdf"
    assert cached_pdf.exists()
    assert request_counts == {"api": 1, "pdf": 1}

    # Second load should reuse cached PDF without downloading again
    doc2 = loader.load("arXiv:1706.03762v5")
    assert doc2.title == "Attention Is All You Need"
    assert request_counts == {"api": 2, "pdf": 1}
    client.close()


def test_arxiv_loader_raises_on_http_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    loader = ArxivLoader(cache_dir=tmp_path / "cache", client=client)

    with pytest.raises(IngestionError, match="HTTP request to arXiv failed"):
        loader.load("1706.03762")
    client.close()


# ---------------------------------------------------------------------------
# load_paper dispatch tests
# ---------------------------------------------------------------------------


def test_load_paper_dispatches_markdown_and_pdf(tmp_path: Path) -> None:
    md_file = tmp_path / "paper.md"
    md_file.write_text("# Fast Dispatch\n\n## Abstract\nQuick summary.", encoding="utf-8")

    md_doc = load_paper(md_file, cache_dir=tmp_path / "cache")
    assert md_doc.source_type == "markdown"
    assert md_doc.title == "Fast Dispatch"

    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(_create_sample_pdf_bytes())
    pdf_doc = load_paper(pdf_file, cache_dir=tmp_path / "cache")
    assert pdf_doc.source_type == "pdf"
    assert pdf_doc.title == "Attention Is All You Need"


def test_load_paper_error_cases(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="empty"):
        load_paper("")

    with pytest.raises(IngestionError, match="not found"):
        load_paper(tmp_path / "missing_paper.pdf")

    unsupported = tmp_path / "paper.docx"
    unsupported.write_text("dummy", encoding="utf-8")
    with pytest.raises(IngestionError, match="Unsupported local file extension"):
        load_paper(unsupported)

    with pytest.raises(IngestionError, match="directory"):
        load_paper(tmp_path)
