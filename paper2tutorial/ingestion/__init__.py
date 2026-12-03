"""Paper ingestion loaders for PDF, arXiv, Markdown, and plain text sources."""

from paper2tutorial.ingestion.arxiv_loader import ArxivLoader
from paper2tutorial.ingestion.base import BaseLoader, load_paper, parse_arxiv_id
from paper2tutorial.ingestion.pdf_loader import PDFLoader
from paper2tutorial.ingestion.text_loader import TextLoader

__all__ = [
    "ArxivLoader",
    "BaseLoader",
    "PDFLoader",
    "TextLoader",
    "load_paper",
    "parse_arxiv_id",
]
