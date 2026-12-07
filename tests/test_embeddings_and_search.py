"""Unit tests for core/embedder.py and core/search_engine.py using a mock model."""

from pathlib import Path

import numpy as np
import pytest

from core import config, database
from core.embedder import (
    Embedder,
    compute_document_embedding,
    deserialize_vector,
    l2_normalize,
    serialize_vector,
)
from core.search_engine import semantic_search


class MockSentenceTransformer:
    """Deterministic keyword-based mock model for fast unit testing."""

    max_seq_length = 256

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    def get_sentence_embedding_dimension(self) -> int:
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
            # Axis 0: graph / knowledge graph
            if "graph" in lower or "network" in lower:
                vecs[i, 0] += 3.0
            # Axis 1: attention / transformer
            if "attention" in lower or "transformer" in lower:
                vecs[i, 1] += 3.0
            # Axis 2: clustering / kmeans
            if "cluster" in lower or "kmeans" in lower:
                vecs[i, 2] += 3.0
            # Small deterministic fallback so vectors are non-zero
            vecs[i, 3] += 0.1
        if normalize_embeddings:
            return l2_normalize(vecs)
        return vecs


@pytest.fixture()
def mock_embedder() -> Embedder:
    return Embedder(
        model_name=config.EMBEDDING_MODEL_NAME,
        device="cpu",
        model=MockSentenceTransformer(dim=8),
    )


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_search.db"
    database.init_db(db_path)
    return db_path


def test_empty_input_handling(mock_embedder: Embedder) -> None:
    empty_batch = mock_embedder.encode_texts([])
    assert empty_batch.shape == (0, 8)
    assert empty_batch.dtype == np.float32

    blank_batch = mock_embedder.encode_texts(["   ", "\n\t"])
    assert blank_batch.shape == (0, 8)

    assert mock_embedder.encode_text("") is None
    assert mock_embedder.encode_text("   ") is None


def test_embedding_shape_dtype_and_l2_normalization(mock_embedder: Embedder) -> None:
    vecs = mock_embedder.encode_texts(
        ["Knowledge graph paper", "Transformer attention mechanism"]
    )
    assert vecs.shape == (2, 8)
    assert vecs.dtype == np.float32
    assert np.all(np.isfinite(vecs))
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)

    # Identical text must produce consistent embeddings
    repeat = mock_embedder.encode_texts(["Knowledge graph paper"])
    assert np.allclose(vecs[0], repeat[0], atol=1e-6)


def test_serialization_deserialization_and_doc_embedding(mock_embedder: Embedder) -> None:
    vecs = mock_embedder.encode_texts(
        ["Knowledge graph paper", "Graph neural network"]
    )
    blob = serialize_vector(vecs[0], expected_dim=8)
    assert len(blob) == 8 * 4

    restored = deserialize_vector(
        blob=blob,
        expected_dim=8,
        expected_dtype="float32",
        expected_model=config.EMBEDDING_MODEL_NAME,
        actual_model=config.EMBEDDING_MODEL_NAME,
        actual_dtype="float32",
    )
    assert restored.dtype == np.float32
    assert np.allclose(restored, vecs[0], atol=1e-6)

    doc_vec = compute_document_embedding(vecs, expected_dim=8)
    assert doc_vec is not None
    assert doc_vec.shape == (8,)
    assert np.isclose(np.linalg.norm(doc_vec), 1.0, atol=1e-6)


def test_dimension_and_model_mismatch_validation() -> None:
    vec = np.ones(8, dtype=np.float32)
    with pytest.raises(ValueError):
        serialize_vector(vec, expected_dim=16)

    blob = serialize_vector(vec, expected_dim=8)
    with pytest.raises(ValueError, match="Byte length mismatch"):
        deserialize_vector(blob, expected_dim=16)

    with pytest.raises(ValueError, match="Model mismatch"):
        deserialize_vector(
            blob,
            expected_dim=8,
            expected_model="model-a",
            actual_model="model-b",
        )


def test_semantic_search_ranking_and_page_references(
    temp_db: Path, mock_embedder: Embedder
) -> None:
    p1 = database.insert_paper(
        title="Attention Mechanisms",
        filename="attn.pdf",
        file_path="data/uploads/attn.pdf",
        file_hash="h1",
        page_count=10,
        db_path=temp_db,
    )
    p2 = database.insert_paper(
        title="Knowledge Graph Foundations",
        filename="kg.pdf",
        file_path="data/uploads/kg.pdf",
        file_hash="h2",
        page_count=12,
        db_path=temp_db,
    )

    texts = [
        "Transformer self-attention layers.",
        "Knowledge graph embeddings and network topology.",
    ]
    vecs = mock_embedder.encode_texts(texts)

    database.insert_chunks(
        [
            {
                "paper_id": p1,
                "chunk_index": 0,
                "start_page": 2,
                "end_page": 3,
                "text": texts[0],
                "embedding": serialize_vector(vecs[0], 8),
                "model_name": mock_embedder.model_name,
                "vector_dim": 8,
                "dtype": "float32",
            },
            {
                "paper_id": p2,
                "chunk_index": 0,
                "start_page": 5,
                "end_page": 6,
                "text": texts[1],
                "embedding": serialize_vector(vecs[1], 8),
                "model_name": mock_embedder.model_name,
                "vector_dim": 8,
                "dtype": "float32",
            },
        ],
        db_path=temp_db,
    )

    results = semantic_search("knowledge graph network", mock_embedder, top_k=5, db_path=temp_db)
    assert len(results) == 2
    assert results[0].paper_id == p2
    assert results[0].paper_title == "Knowledge Graph Foundations"
    assert results[0].start_page == 5
    assert results[0].end_page == 6
    assert results[0].similarity_score > results[1].similarity_score

    top_1 = semantic_search("knowledge graph network", mock_embedder, top_k=1, db_path=temp_db)
    assert len(top_1) == 1
    assert top_1[0].paper_id == p2


def test_search_empty_db_invalid_query_and_corrupted_vectors(
    temp_db: Path, mock_embedder: Embedder
) -> None:
    # Empty database
    assert semantic_search("attention", mock_embedder, db_path=temp_db) == []
    # Empty / invalid queries
    assert semantic_search("", mock_embedder, db_path=temp_db) == []
    assert semantic_search("   ", mock_embedder, db_path=temp_db) == []
    assert semantic_search("attention", mock_embedder, top_k=0, db_path=temp_db) == []

    # Insert one corrupted vector and one from a different model
    p1 = database.insert_paper(
        title="Corrupt Vector Paper",
        filename="bad.pdf",
        file_path="data/uploads/bad.pdf",
        file_hash="bad_hash",
        page_count=1,
        db_path=temp_db,
    )
    database.insert_chunks(
        [
            {
                "paper_id": p1,
                "chunk_index": 0,
                "start_page": 1,
                "end_page": 1,
                "text": "Corrupted bytes.",
                "embedding": b"short",
                "model_name": mock_embedder.model_name,
                "vector_dim": 8,
                "dtype": "float32",
            },
            {
                "paper_id": p1,
                "chunk_index": 1,
                "start_page": 1,
                "end_page": 1,
                "text": "Different model.",
                "embedding": np.ones(8, dtype=np.float32).tobytes(),
                "model_name": "incompatible-model",
                "vector_dim": 8,
                "dtype": "float32",
            },
        ],
        db_path=temp_db,
    )

    assert semantic_search("attention", mock_embedder, db_path=temp_db) == []


def test_search_multiple_chunks_same_paper_dedup_and_distinct(
    temp_db: Path, mock_embedder: Embedder
) -> None:
    p1 = database.insert_paper(
        title="Multi-Topic Paper",
        filename="multi.pdf",
        file_path="data/uploads/multi.pdf",
        file_hash="multi_hash",
        page_count=6,
        db_path=temp_db,
    )

    # Chunk 0 & 1 are nearly identical (both pure graph); Chunk 2 is distinct (graph + clustering)
    texts = [
        "Knowledge graph structure.",
        "Knowledge graph network structure.",
        "Knowledge graph clustering with kmeans.",
    ]
    vecs = mock_embedder.encode_texts(texts)

    database.insert_chunks(
        [
            {
                "paper_id": p1,
                "chunk_index": idx,
                "start_page": idx + 1,
                "end_page": idx + 1,
                "text": texts[idx],
                "embedding": serialize_vector(vecs[idx], 8),
                "model_name": mock_embedder.model_name,
                "vector_dim": 8,
                "dtype": "float32",
            }
            for idx in range(3)
        ],
        db_path=temp_db,
    )

    results = semantic_search(
        "knowledge graph",
        mock_embedder,
        top_k=5,
        db_path=temp_db,
        max_chunks_per_paper=2,
        dedup_similarity_threshold=0.92,
    )
    # Chunk 1 is suppressed as near-duplicate of Chunk 0; Chunk 2 is kept as distinct
    assert len(results) == 2
    passages = {r.matching_passage for r in results}
    assert "Knowledge graph clustering with kmeans." in passages
