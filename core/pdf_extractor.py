"""PDF text and metadata extraction using PyMuPDF (fitz)."""

from dataclasses import dataclass
import hashlib
from typing import Optional

import fitz  # PyMuPDF


class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class EmptyPDFError(PDFExtractionError):
    """Raised when the PDF bytes are empty or the document has zero pages."""


class EncryptedPDFError(PDFExtractionError):
    """Raised when the PDF is password-protected and cannot be read."""


class CorruptPDFError(PDFExtractionError):
    """Raised when the PDF bytes cannot be parsed as a valid PDF."""


@dataclass(frozen=True)
class PageText:
    """Extracted text for a single 1-based PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PDFMetadata:
    """Available PDF metadata without inventing missing fields."""

    title: Optional[str]
    author: Optional[str]
    subject: Optional[str]
    creator: Optional[str]
    page_count: int


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured output from extracting a PDF document."""

    file_hash: str
    metadata: PDFMetadata
    pages: list[PageText]
    total_chars: int
    has_sufficient_text: bool
    is_scanned: bool


def _clean_metadata_value(value: Optional[str]) -> Optional[str]:
    """Return stripped metadata string or None if missing/blank."""
    if not value:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def extract_pdf(
    pdf_bytes: bytes,
    min_text_chars: int = 50,
) -> PDFExtractionResult:
    """Extract page-by-page text, metadata, and SHA-256 hash from PDF bytes.

    Args:
        pdf_bytes: Raw bytes of the PDF file.
        min_text_chars: Minimum non-whitespace character count required to treat
            the PDF as having extractable text (below this is flagged as scanned).

    Raises:
        EmptyPDFError: If `pdf_bytes` is empty or the PDF has 0 pages.
        CorruptPDFError: If PyMuPDF cannot open/parse the PDF bytes.
        EncryptedPDFError: If the PDF requires a password to read.
    """
    if not pdf_bytes:
        raise EmptyPDFError("PDF input is empty (0 bytes).")

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptPDFError(f"Failed to open PDF: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise EncryptedPDFError("PDF is password-protected and cannot be extracted.")

        page_count = doc.page_count
        if page_count == 0:
            raise EmptyPDFError("PDF contains 0 pages.")

        raw_meta = doc.metadata or {}
        metadata = PDFMetadata(
            title=_clean_metadata_value(raw_meta.get("title")),
            author=_clean_metadata_value(raw_meta.get("author")),
            subject=_clean_metadata_value(raw_meta.get("subject")),
            creator=_clean_metadata_value(raw_meta.get("creator")),
            page_count=page_count,
        )

        pages: list[PageText] = []
        total_chars = 0
        for idx in range(page_count):
            page = doc.load_page(idx)
            text = page.get_text("text") or ""
            total_chars += len(text.strip())
            pages.append(PageText(page_number=idx + 1, text=text))

        has_sufficient_text = total_chars >= min_text_chars
        return PDFExtractionResult(
            file_hash=file_hash,
            metadata=metadata,
            pages=pages,
            total_chars=total_chars,
            has_sufficient_text=has_sufficient_text,
            is_scanned=not has_sufficient_text,
        )
    finally:
        doc.close()
