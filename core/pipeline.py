"""End-to-end backend pipeline connecting PDF extraction, preprocessing, embeddings, search, and graph."""

from dataclasses import dataclass
from pathlib import Path

from core import config, database, graph_builder, pdf_extractor, preprocessor, search_engine
from core.embedder import Embedder, compute_document_embedding, serialize_vector


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of ingesting a single PDF into PaperGraph AI."""

    status: str  # "ingested", "duplicate", or "scanned_warning"
    paper_id: int
    title: str
    page_count: int
    chunk_count: int
    keyword_count: int
    is_scanned: bool
    message: str


def ingest_pdf_bytes(
    pdf_bytes: bytes,
    filename: str,
    embedder: Embedder | None = None,
    db_path: Path | None = None,
    uploads_dir: Path | None = None,
) -> IngestionResult:
    """Run the full, atomic ingestion pipeline for an uploaded PDF.

    Steps:
        1. Ensure DB schema exists and extract PDF text, metadata, and SHA-256 hash.
        2. Detect duplicates via `file_hash`.
        3. Check for scanned/empty-text PDFs BEFORE persisting files or DB records.
        4. Clean & chunk pages (preserving `start_page`/`end_page`).
        5. Generate normalized float32 chunk embeddings + aggregate document embedding.
        6. Save raw PDF to `uploads_dir` and execute all SQLite writes in a single
           transaction, rolling back and deleting the saved file on any failure.
    """
    database.init_db(db_path)

    extraction = pdf_extractor.extract_pdf(pdf_bytes)
    existing = database.get_paper_by_hash(extraction.file_hash, db_path=db_path)
    if existing is not None:
        return IngestionResult(
            status="duplicate",
            paper_id=int(existing["id"]),
            title=str(existing["title"]),
            page_count=int(existing["page_count"]),
            chunk_count=len(database.get_chunks_by_paper(int(existing["id"]), db_path=db_path)),
            keyword_count=len(database.get_keywords_by_paper(int(existing["id"]), db_path=db_path)),
            is_scanned=False,
            message=f"Duplicate PDF detected (already stored as '{existing['title']}').",
        )

    safe_name = Path(filename).name
    display_title = extraction.metadata.title or Path(safe_name).stem

    if extraction.is_scanned:
        return IngestionResult(
            status="scanned_warning",
            paper_id=0,
            title=display_title,
            page_count=extraction.metadata.page_count,
            chunk_count=0,
            keyword_count=0,
            is_scanned=True,
            message="PDF has insufficient extractable text (likely scanned/image-only). OCR is not enabled.",
        )

    chunks = preprocessor.chunk_pages(extraction.pages, paper_id=0)
    if not chunks:
        return IngestionResult(
            status="scanned_warning",
            paper_id=0,
            title=display_title,
            page_count=extraction.metadata.page_count,
            chunk_count=0,
            keyword_count=0,
            is_scanned=True,
            message="No usable text chunks remained after preprocessing.",
        )

    # Compute all embeddings in memory before touching disk or SQLite
    active_embedder = embedder if embedder is not None else Embedder()
    chunk_texts = [c.text for c in chunks]
    chunk_vectors = active_embedder.encode_texts(chunk_texts)
    if chunk_vectors.shape[0] != len(chunks):
        raise ValueError(
            f"Embedding count mismatch: got {chunk_vectors.shape[0]} vectors for {len(chunks)} chunks."
        )

    serialized_chunks = [
        serialize_vector(vec, expected_dim=active_embedder.vector_dim)
        for vec in chunk_vectors
    ]
    doc_vec = compute_document_embedding(chunk_vectors, expected_dim=active_embedder.vector_dim)
    doc_blob = (
        serialize_vector(doc_vec, expected_dim=active_embedder.vector_dim)
        if doc_vec is not None
        else None
    )

    target_uploads = Path(uploads_dir) if uploads_dir is not None else config.UPLOADS_DIR
    target_uploads.mkdir(parents=True, exist_ok=True)
    saved_path = target_uploads / f"{extraction.file_hash[:12]}_{safe_name}"

    saved_path.write_bytes(pdf_bytes)
    try:
        with database.get_connection(db_path) as conn:
            paper_id = database.insert_paper(
                title=display_title,
                author=extraction.metadata.author,
                filename=safe_name,
                file_path=str(saved_path),
                file_hash=extraction.file_hash,
                page_count=extraction.metadata.page_count,
                db_path=db_path,
                conn=conn,
            )

            chunk_records = []
            for chunk, vec_blob in zip(chunks, serialized_chunks):
                record = chunk.to_dict()
                record["paper_id"] = paper_id
                record["embedding"] = vec_blob
                record["model_name"] = active_embedder.model_name
                record["vector_dim"] = active_embedder.vector_dim
                record["dtype"] = active_embedder.dtype
                chunk_records.append(record)

            database.insert_chunks(chunk_records, db_path=db_path, conn=conn)

            if doc_blob is not None:
                database.update_paper_embedding(
                    paper_id=paper_id,
                    doc_embedding=doc_blob,
                    model_name=active_embedder.model_name,
                    vector_dim=active_embedder.vector_dim,
                    dtype=active_embedder.dtype,
                    db_path=db_path,
                    conn=conn,
                )

            keywords_by_paper = graph_builder.refresh_corpus_keywords(
                db_path=db_path,
                conn=conn,
            )
            kw_count = len(keywords_by_paper.get(paper_id, []))
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    return IngestionResult(
        status="ingested",
        paper_id=paper_id,
        title=display_title,
        page_count=extraction.metadata.page_count,
        chunk_count=len(chunk_records),
        keyword_count=kw_count,
        is_scanned=False,
        message=f"Ingested '{display_title}' ({len(chunk_records)} chunks, {kw_count} keywords).",
    )


def search_papers(
    query: str,
    embedder: Embedder | None = None,
    top_k: int = config.DEFAULT_SEARCH_TOP_K,
    db_path: Path | None = None,
) -> list[search_engine.SearchResult]:
    """Run semantic search across all stored paper chunks."""
    active_embedder = embedder if embedder is not None else Embedder()
    return search_engine.semantic_search(
        query=query,
        embedder=active_embedder,
        top_k=top_k,
        db_path=db_path,
    )


def get_knowledge_graph(
    model_name: str = config.EMBEDDING_MODEL_NAME,
    similarity_threshold: float = config.SIMILARITY_THRESHOLD,
    expected_dim: int = config.EMBEDDING_DIM,
    db_path: Path | None = None,
) -> graph_builder.GraphBuildResult:
    """Build and return the current PaperGraph knowledge graph."""
    return graph_builder.build_knowledge_graph(
        model_name=model_name,
        similarity_threshold=similarity_threshold,
        expected_dim=expected_dim,
        db_path=db_path,
    )


def get_collection_stats(
    similarity_threshold: float = config.SIMILARITY_THRESHOLD,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Return collection statistics for the UI sidebar and overview KPIs."""
    database.init_db(db_path)
    counts = database.get_collection_counts(db_path=db_path)
    kg = graph_builder.build_knowledge_graph(
        similarity_threshold=similarity_threshold,
        db_path=db_path,
    )
    counts["similarity_edges"] = kg.similarity_edge_count
    return counts


def list_indexed_papers(db_path: Path | None = None) -> list[dict]:
    """Return all indexed papers enriched with chunk and keyword counts."""
    database.init_db(db_path)
    papers = database.list_papers(db_path=db_path)
    enriched: list[dict] = []
    for paper in papers:
        pid = int(paper["id"])
        paper_copy = dict(paper)
        paper_copy["chunk_count"] = len(database.get_chunks_by_paper(pid, db_path=db_path))
        paper_copy["keyword_count"] = len(database.get_keywords_by_paper(pid, db_path=db_path))
        enriched.append(paper_copy)
    return enriched


def remove_paper(paper_id: int, db_path: Path | None = None) -> bool:
    """Safely delete a paper, its stored PDF file, and refresh corpus keywords."""
    paper = database.get_paper(paper_id, db_path=db_path)
    if paper is None:
        return False

    deleted = database.delete_paper(paper_id, db_path=db_path)
    if deleted:
        file_path = Path(str(paper["file_path"]))
        if file_path.exists():
            file_path.unlink(missing_ok=True)
        graph_builder.refresh_corpus_keywords(db_path=db_path)
    return deleted
