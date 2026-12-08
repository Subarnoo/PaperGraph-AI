"""Integration tests for core/graph_builder.py and core/pipeline.py."""

from pathlib import Path

import pymupdf
import numpy as np
import pytest

from core import config, database, pipeline
from core.embedder import Embedder, l2_normalize
from core.graph_builder import build_knowledge_graph


class MockPipelineModel:
    """Deterministic mock SentenceTransformer for end-to-end pipeline tests."""

    max_seq_length = 256

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vecs = np.zeros((len(sentences), self._dim), dtype=np.float32)
        for i, text in enumerate(sentences):
            lower = text.lower()
            if "graph" in lower or "network" in lower:
                vecs[i, 0] += 3.0
            if "attention" in lower or "transformer" in lower:
                vecs[i, 1] += 3.0
            if "biology" in lower or "protein" in lower:
                vecs[i, 2] += 3.0
            vecs[i, 3] += 0.1
        return l2_normalize(vecs) if normalize_embeddings else vecs


def _make_pdf(pages: list[str], title: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if title:
        doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def mock_embedder() -> Embedder:
    return Embedder(
        model_name=config.EMBEDDING_MODEL_NAME,
        device="cpu",
        model=MockPipelineModel(dim=8),
    )


def test_knowledge_graph_empty_db(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.db"
    database.init_db(db_path)

    res = build_knowledge_graph(expected_dim=8, db_path=db_path)
    assert res.status == "empty"
    assert res.paper_count == 0
    assert res.keyword_count == 0
    assert res.graph.number_of_nodes() == 0
    assert res.graph.number_of_edges() == 0


def test_end_to_end_pipeline_and_knowledge_graph(
    tmp_path: Path, mock_embedder: Embedder
) -> None:
    db_path = tmp_path / "pipeline.db"
    uploads_dir = tmp_path / "uploads"

    pdf1 = _make_pdf(
        [
            "Knowledge graph neural networks represent scientific papers and semantic similarity.",
            "Graph embeddings capture citation topology and shared keywords across research.",
        ],
        title="Graph Intelligence",
    )
    pdf2 = _make_pdf(
        [
            "Semantic knowledge graph construction links research papers by network similarity.",
        ],
        title="Semantic Networks",
    )
    pdf3 = _make_pdf(
        [
            "Protein folding biology uses molecular dynamics and amino acid sequences.",
        ],
        title="Protein Biology",
    )

    r1 = pipeline.ingest_pdf_bytes(
        pdf1, "graph1.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    assert r1.status == "ingested"
    assert r1.chunk_count >= 1
    assert r1.keyword_count > 0

    # Duplicate upload should be detected by SHA-256 hash
    r1_dup = pipeline.ingest_pdf_bytes(
        pdf1, "graph1_copy.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    assert r1_dup.status == "duplicate"
    assert r1_dup.paper_id == r1.paper_id

    r2 = pipeline.ingest_pdf_bytes(
        pdf2, "graph2.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    r3 = pipeline.ingest_pdf_bytes(
        pdf3, "bio.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    assert r2.status == "ingested"
    assert r3.status == "ingested"

    # Scanned PDF should return warning without polluting DB or uploads
    scanned_pdf = _make_pdf(["", "  "])
    uploads_before = set(uploads_dir.iterdir())
    r_scan = pipeline.ingest_pdf_bytes(
        scanned_pdf, "scan.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    assert r_scan.status == "scanned_warning"
    assert r_scan.is_scanned is True
    assert r_scan.paper_id == 0
    assert set(uploads_dir.iterdir()) == uploads_before
    assert len(database.list_papers(db_path=db_path)) == 3

    # Semantic search through pipeline facade
    hits = pipeline.search_papers("protein amino acid biology", embedder=mock_embedder, db_path=db_path)
    assert len(hits) >= 1
    assert hits[0].paper_id == r3.paper_id
    assert hits[0].start_page == 1

    # Knowledge graph construction
    kg = pipeline.get_knowledge_graph(
        model_name=mock_embedder.model_name,
        similarity_threshold=0.80,
        expected_dim=8,
        db_path=db_path,
    )
    assert kg.status == "ok"
    assert kg.paper_count == 3  # Scanned PDF is excluded from papers and knowledge graph
    assert kg.keyword_count > 0
    assert kg.keyword_edge_count > 0
    assert kg.similarity_edge_count == 1  # Only r1 <-> r2 are similar

    # Verify node metadata and edge relationship labels
    assert kg.graph.nodes[f"paper:{r1.paper_id}"]["node_type"] == "paper"
    assert kg.graph.nodes[f"paper:{r1.paper_id}"]["title"] == "Graph Intelligence"

    sim_edge = kg.graph.get_edge_data(f"paper:{r1.paper_id}", f"paper:{r2.paper_id}")
    assert sim_edge is not None
    assert sim_edge["relationship"] == "SIMILAR_TO"
    assert sim_edge["similarity"] >= 0.80

    # Ensure no SIMILAR_TO edge between Graph Intelligence and Protein Biology
    assert not kg.graph.has_edge(f"paper:{r1.paper_id}", f"paper:{r3.paper_id}")

    # Verify all edges only use supported relationship types
    relationships = {data["relationship"] for _, _, data in kg.graph.edges(data=True)}
    assert relationships.issubset({"PAPER_HAS_KEYWORD", "SIMILAR_TO"})


def test_knowledge_graph_ignores_mismatched_model_embeddings(
    tmp_path: Path, mock_embedder: Embedder
) -> None:
    db_path = tmp_path / "mismatch.db"
    uploads_dir = tmp_path / "uploads"

    pdf1 = _make_pdf(
        ["Knowledge graph networks and semantic search enable structured research discovery across papers."],
        title="Paper A",
    )
    pdf2 = _make_pdf(
        ["Knowledge graph networks and dense vector embeddings connect related academic literature."],
        title="Paper B",
    )

    r1 = pipeline.ingest_pdf_bytes(
        pdf1, "a.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    other_embedder = Embedder(
        model_name="other-model",
        device="cpu",
        model=MockPipelineModel(dim=8),
    )
    pipeline.ingest_pdf_bytes(
        pdf2, "b.pdf", embedder=other_embedder, db_path=db_path, uploads_dir=uploads_dir
    )

    kg = build_knowledge_graph(
        model_name=mock_embedder.model_name,
        similarity_threshold=0.50,
        expected_dim=8,
        db_path=db_path,
    )
    # Paper B has a different model_name, so no SIMILAR_TO edge should be created
    assert kg.similarity_edge_count == 0
    assert kg.graph.has_node(f"paper:{r1.paper_id}")


def _assert_clean_state_and_retry_succeeds(
    pdf_bytes: bytes,
    filename: str,
    mock_embedder: Embedder,
    db_path: Path,
    uploads_dir: Path,
) -> None:
    """Verify DB and uploads directory are clean after failure, and retry succeeds."""
    assert database.list_papers(db_path=db_path) == []
    with database.get_connection(db_path) as conn:
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        kw_count = conn.execute("SELECT COUNT(*) FROM keywords").fetchone()[0]
    assert chunk_count == 0
    assert kw_count == 0
    if uploads_dir.exists():
        assert list(uploads_dir.iterdir()) == []

    # Retrying the same PDF must succeed cleanly
    retry_res = pipeline.ingest_pdf_bytes(
        pdf_bytes, filename, embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    assert retry_res.status == "ingested"
    assert len(database.list_papers(db_path=db_path)) == 1


def test_ingestion_rollback_on_embedding_failure(
    tmp_path: Path, mock_embedder: Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "fail_embed.db"
    uploads_dir = tmp_path / "uploads"
    pdf = _make_pdf(
        ["Knowledge graph embeddings and semantic search support reliable academic paper retrieval."],
        title="Retry Paper",
    )

    def boom(_texts):
        raise RuntimeError("Simulated embedding failure")

    monkeypatch.setattr(mock_embedder, "encode_texts", boom)
    with pytest.raises(RuntimeError, match="Simulated embedding failure"):
        pipeline.ingest_pdf_bytes(
            pdf, "retry.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
        )

    monkeypatch.undo()
    _assert_clean_state_and_retry_succeeds(pdf, "retry.pdf", mock_embedder, db_path, uploads_dir)


def test_ingestion_rollback_on_chunk_insertion_failure(
    tmp_path: Path, mock_embedder: Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "fail_chunks.db"
    uploads_dir = tmp_path / "uploads"
    pdf = _make_pdf(
        ["Knowledge graph embeddings and semantic search support reliable academic paper retrieval."],
        title="Chunk Fail",
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("Simulated chunk insertion failure")

    monkeypatch.setattr(database, "insert_chunks", boom)
    with pytest.raises(RuntimeError, match="Simulated chunk insertion failure"):
        pipeline.ingest_pdf_bytes(
            pdf, "chunk_fail.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
        )

    monkeypatch.undo()
    _assert_clean_state_and_retry_succeeds(pdf, "chunk_fail.pdf", mock_embedder, db_path, uploads_dir)


def test_ingestion_rollback_on_db_persistence_failure(
    tmp_path: Path, mock_embedder: Embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    db_path = tmp_path / "fail_db.db"
    uploads_dir = tmp_path / "uploads"
    pdf = _make_pdf(
        ["Knowledge graph embeddings and semantic search support reliable academic paper retrieval."],
        title="DB Fail",
    )

    def boom(*_args, **_kwargs):
        raise sqlite3.OperationalError("Simulated DB persistence failure")

    monkeypatch.setattr(database, "update_paper_embedding", boom)
    with pytest.raises(sqlite3.OperationalError, match="Simulated DB persistence failure"):
        pipeline.ingest_pdf_bytes(
            pdf, "db_fail.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
        )

    monkeypatch.undo()
    _assert_clean_state_and_retry_succeeds(pdf, "db_fail.pdf", mock_embedder, db_path, uploads_dir)


def test_scanned_and_empty_text_pdf_leave_db_and_uploads_unchanged(
    tmp_path: Path, mock_embedder: Embedder
) -> None:
    db_path = tmp_path / "scanned.db"
    uploads_dir = tmp_path / "uploads"

    scanned_pdf = _make_pdf(["", "   "])
    res = pipeline.ingest_pdf_bytes(
        scanned_pdf, "scanned.pdf", embedder=mock_embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    assert res.status == "scanned_warning"
    assert res.paper_id == 0
    assert database.list_papers(db_path=db_path) == []
    assert not uploads_dir.exists() or list(uploads_dir.iterdir()) == []
