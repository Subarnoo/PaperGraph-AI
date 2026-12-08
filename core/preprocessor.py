"""Text cleaning, page-aware chunking, and TF-IDF keyword extraction."""

from dataclasses import asdict, dataclass
import re
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from core import config
from core.pdf_extractor import PageText

_ACADEMIC_STOP_WORDS = list(
    ENGLISH_STOP_WORDS
    | {
        "et",
        "al",
        "arxiv",
        "preprint",
        "fig",
        "figure",
        "table",
        "section",
        "eq",
        "equation",
        "http",
        "https",
        "org",
        "pdf",
        "pp",
        "vol",
        "doi",
    }
)

# Control characters excluding tab (\x09), newline (\x0a), and carriage return (\x0d)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\xad]")
# Line-break hyphenation: join split words when continuation starts with lowercase
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class TextChunk:
    """A cleaned text chunk with accurate source paper and page-range metadata."""

    paper_id: int
    chunk_index: int
    text: str
    start_page: int
    end_page: int
    word_count: int

    def to_dict(self) -> dict:
        """Convert chunk to a dictionary compatible with database.insert_chunks."""
        return asdict(self)


def clean_text(text: str) -> str:
    """Clean extracted PDF text while preserving scientific terms, punctuation, and equations."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _HYPHEN_BREAK_RE.sub(r"\1\2", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def chunk_pages(
    pages: Sequence[PageText],
    paper_id: int,
    chunk_size: int = config.CHUNK_SIZE_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
    min_words: int = 1,
) -> list[TextChunk]:
    """Split page-level text into overlapping word chunks with exact start/end pages.

    Args:
        pages: Sequence of PageText objects with 1-based page numbers.
        paper_id: Database ID of the source paper.
        chunk_size: Maximum number of words per chunk (default from config.CHUNK_SIZE_WORDS, 160).
        overlap: Number of overlapping words between consecutive chunks (default from config.CHUNK_OVERLAP_WORDS, 30).
        min_words: Minimum total words required to produce chunks.

    Returns:
        List of TextChunk objects. Returns [] if text is empty or below `min_words`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    if not pages:
        return []

    word_tokens: list[tuple[str, int]] = []
    for page in pages:
        cleaned_page = clean_text(page.text)
        if not cleaned_page:
            continue
        for word in cleaned_page.split():
            word_tokens.append((word, page.page_number))

    if len(word_tokens) < min_words:
        return []

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    chunk_index = 0

    for start_idx in range(0, len(word_tokens), step):
        window = word_tokens[start_idx : start_idx + chunk_size]
        if not window:
            break

        chunks.append(
            TextChunk(
                paper_id=paper_id,
                chunk_index=chunk_index,
                text=" ".join(word for word, _ in window),
                start_page=window[0][1],
                end_page=window[-1][1],
                word_count=len(window),
            )
        )
        chunk_index += 1

        if start_idx + chunk_size >= len(word_tokens):
            break

    return chunks


def extract_tfidf_keywords(
    documents: Sequence[str],
    top_k: int = config.TOP_K_KEYWORDS,
) -> list[list[tuple[str, float]]]:
    """Extract top-K TF-IDF keyphrases (1-2 ngrams) for each document.

    Handles empty or stopword-only documents gracefully by returning empty lists.
    """
    if not documents or top_k <= 0:
        return [[] for _ in documents]

    cleaned_docs = [clean_text(doc) for doc in documents]
    if not any(cleaned_docs):
        return [[] for _ in documents]

    vectorizer = TfidfVectorizer(
        stop_words=_ACADEMIC_STOP_WORDS,
        ngram_range=(1, 2),
        max_features=5000,
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9\-]{1,}\b",
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(cleaned_docs)
    except ValueError:
        # Happens when all documents contain only stopwords or invalid tokens
        return [[] for _ in documents]

    feature_names = vectorizer.get_feature_names_out()
    results: list[list[tuple[str, float]]] = []

    for row_idx in range(tfidf_matrix.shape[0]):
        row = tfidf_matrix.getrow(row_idx)
        if row.nnz == 0:
            results.append([])
            continue

        indices = row.indices
        scores = row.data
        top_order = np.argsort(scores)[::-1][:top_k]
        results.append(
            [(str(feature_names[indices[i]]), float(scores[i])) for i in top_order]
        )

    return results
