"""Unit tests for core/pdf_extractor.py and core/preprocessor.py."""

import hashlib

import pymupdf
import pytest

from core.pdf_extractor import (
    CorruptPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PageText,
    extract_pdf,
)
from core.preprocessor import chunk_pages, clean_text, extract_tfidf_keywords


def _make_pdf_bytes(
    page_texts: list[str],
    metadata: dict[str, str] | None = None,
    password: str | None = None,
) -> bytes:
    """Create an in-memory PDF using PyMuPDF for testing."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if metadata is not None:
        doc.set_metadata(metadata)
    if password:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw="owner-secret",
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def test_extract_valid_multipage_pdf_with_metadata() -> None:
    p1 = "Page one discusses neural networks and attention mechanisms in detail."
    p2 = "Page two covers graph embeddings and semantic similarity metrics."
    pdf_bytes = _make_pdf_bytes(
        [p1, p2],
        metadata={
            "title": "PaperGraph Study",
            "author": "Ada Lovelace",
            "subject": "Knowledge Graphs",
            "creator": "PyMuPDF Test",
        },
    )

    result = extract_pdf(pdf_bytes)
    assert result.file_hash == hashlib.sha256(pdf_bytes).hexdigest()
    assert result.metadata.title == "PaperGraph Study"
    assert result.metadata.author == "Ada Lovelace"
    assert result.metadata.subject == "Knowledge Graphs"
    assert result.metadata.creator == "PyMuPDF Test"
    assert result.metadata.page_count == 2
    assert result.has_sufficient_text is True
    assert result.is_scanned is False
    assert [p.page_number for p in result.pages] == [1, 2]
    assert "neural networks" in result.pages[0].text
    assert "graph embeddings" in result.pages[1].text


def test_extract_pdf_missing_metadata_returns_none() -> None:
    pdf_bytes = _make_pdf_bytes(
        ["Sufficient extractable scientific text for testing missing metadata fields."],
        metadata={},
    )
    result = extract_pdf(pdf_bytes)
    assert result.metadata.title is None
    assert result.metadata.author is None
    assert result.metadata.subject is None


def test_extract_scanned_pdf_flagged_as_insufficient_text() -> None:
    # A 2-page PDF with no extractable text simulates a scanned/image-only PDF
    pdf_bytes = _make_pdf_bytes(["", "   "])
    result = extract_pdf(pdf_bytes)
    assert result.metadata.page_count == 2
    assert result.total_chars == 0
    assert result.is_scanned is True
    assert result.has_sufficient_text is False


def test_extract_error_cases() -> None:
    with pytest.raises(EmptyPDFError):
        extract_pdf(b"")

    with pytest.raises(CorruptPDFError):
        extract_pdf(b"%PDF-corrupt-not-valid-content")

    encrypted_bytes = _make_pdf_bytes(["Secret paper text."], password="pass123")
    with pytest.raises(EncryptedPDFError):
        extract_pdf(encrypted_bytes)


def test_clean_text_preserves_equations_and_fixes_hyphenation() -> None:
    raw = "Trans-\nformer models\x00 compute α + β = 1.0\r\n\r\n\r\nwith   attention."
    cleaned = clean_text(raw)
    assert "Transformer models" in cleaned
    assert "\x00" not in cleaned
    assert "α + β = 1.0" in cleaned
    assert "with attention." in cleaned


def test_chunk_pages_tracks_multipage_spans_and_overlap() -> None:
    pages = [
        PageText(page_number=1, text=" ".join(f"p1w{i}" for i in range(6))),
        PageText(page_number=2, text=" ".join(f"p2w{i}" for i in range(6))),
        PageText(page_number=3, text=" ".join(f"p3w{i}" for i in range(4))),
    ]
    # Total = 16 words. chunk_size=8, overlap=2 -> step=6
    # Chunk 0: indices 0..7 (p1:0..5, p2:0..1) -> pages 1..2
    # Chunk 1: indices 6..13 (p2:0..5, p3:0..1) -> pages 2..3
    # Chunk 2: indices 12..15 (p3:0..3) -> pages 3..3
    chunks = chunk_pages(pages, paper_id=42, chunk_size=8, overlap=2)

    assert len(chunks) == 3
    assert all(c.paper_id == 42 for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]

    assert (chunks[0].start_page, chunks[0].end_page, chunks[0].word_count) == (1, 2, 8)
    assert (chunks[1].start_page, chunks[1].end_page, chunks[1].word_count) == (2, 3, 8)
    assert (chunks[2].start_page, chunks[2].end_page, chunks[2].word_count) == (3, 3, 4)

    # Verify 2-word overlap between chunk 0 and chunk 1
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]


def test_chunk_pages_empty_and_validation() -> None:
    assert chunk_pages([], paper_id=1) == []
    assert chunk_pages([PageText(1, "   ")], paper_id=1) == []
    assert chunk_pages([PageText(1, "only three words")], paper_id=1, min_words=10) == []

    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "hello")], paper_id=1, chunk_size=0)

    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "hello")], paper_id=1, chunk_size=10, overlap=10)


def test_extract_tfidf_keywords_and_empty_handling() -> None:
    docs = [
        "Knowledge graphs connect research papers using semantic embeddings and cosine similarity. Vaswani et al. arXiv.",
        "K-means clustering groups research papers by topic embeddings. Devlin et al. Figure 1.",
        "",
    ]
    keywords = extract_tfidf_keywords(docs, top_k=3)
    assert len(keywords) == 3
    assert len(keywords[0]) == 3
    assert len(keywords[1]) == 3
    assert keywords[2] == []
    extracted_terms = {kw for doc_kws in keywords for kw, _ in doc_kws}
    assert not extracted_terms.intersection({"et", "al", "et al", "arxiv", "figure"})
