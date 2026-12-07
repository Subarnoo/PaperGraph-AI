"""Semantic search over stored chunk embeddings in SQLite."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core import config, database
from core.embedder import Embedder, deserialize_vector


@dataclass(frozen=True)
class SearchResult:
    """A ranked semantic search match linked to its source paper and page range."""

    paper_id: int
    paper_title: str
    chunk_id: int
    matching_passage: str
    start_page: int
    end_page: int
    similarity_score: float


def semantic_search(
    query: str,
    embedder: Embedder,
    top_k: int = config.DEFAULT_SEARCH_TOP_K,
    db_path: Path | None = None,
    max_chunks_per_paper: int = 2,
    dedup_similarity_threshold: float = 0.92,
) -> list[SearchResult]:
    """Search stored paper chunks by cosine similarity to a natural-language query.

    Args:
        query: Natural-language search query.
        embedder: Embedder instance (must match the model used to encode stored chunks).
        top_k: Maximum number of results to return (default 5).
        db_path: Optional SQLite database path override.
        max_chunks_per_paper: Cap on results from a single paper to keep results diverse.
        dedup_similarity_threshold: Cosine similarity threshold above which two chunks
            from the same paper are treated as near-duplicates and suppressed.

    Returns:
        Ranked list of SearchResult objects, or [] if query/database has no valid matches.
    """
    if top_k <= 0:
        return []

    query_vec = embedder.encode_text(query)
    if query_vec is None:
        return []

    rows = database.get_all_embedded_chunks(
        model_name=embedder.model_name,
        db_path=db_path,
    )
    if not rows:
        return []

    valid_rows: list[dict] = []
    vectors: list[np.ndarray] = []

    for row in rows:
        try:
            vec = deserialize_vector(
                blob=row["embedding"],
                expected_dim=embedder.vector_dim,
                expected_dtype=embedder.dtype,
                expected_model=embedder.model_name,
                actual_model=row.get("model_name"),
                actual_dtype=row.get("dtype"),
            )
            if row.get("vector_dim") is not None and int(row["vector_dim"]) != embedder.vector_dim:
                continue
        except (ValueError, TypeError):
            continue

        valid_rows.append(row)
        vectors.append(vec)

    if not vectors:
        return []

    matrix = np.vstack(vectors)
    scores = matrix @ query_vec
    ranked_indices = np.argsort(scores)[::-1]

    results: list[SearchResult] = []
    selected_vecs_by_paper: dict[int, list[np.ndarray]] = {}

    for idx in ranked_indices:
        row = valid_rows[int(idx)]
        paper_id = int(row["paper_id"])
        paper_vecs = selected_vecs_by_paper.setdefault(paper_id, [])

        if len(paper_vecs) >= max_chunks_per_paper:
            continue

        candidate_vec = vectors[int(idx)]
        if any(float(candidate_vec @ prev) >= dedup_similarity_threshold for prev in paper_vecs):
            continue

        paper_vecs.append(candidate_vec)
        results.append(
            SearchResult(
                paper_id=paper_id,
                paper_title=str(row["paper_title"]),
                chunk_id=int(row["id"]),
                matching_passage=str(row["text"]),
                start_page=int(row["start_page"]),
                end_page=int(row["end_page"]),
                similarity_score=float(scores[int(idx)]),
            )
        )

        if len(results) >= top_k:
            break

    return results
