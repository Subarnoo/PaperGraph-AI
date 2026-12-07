"""Unit tests for core/database.py."""

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from core import config, database


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    """Create and initialise an isolated temporary SQLite database."""
    db_path = tmp_path / "test_papergraph.db"
    database.init_db(db_path)
    return db_path


def test_init_db_creates_tables(temp_db: Path) -> None:
    with database.get_connection(temp_db) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    table_names = {row["name"] for row in rows}
    assert {"papers", "chunks", "keywords"}.issubset(table_names)


def test_paper_crud_and_unique_hash(temp_db: Path) -> None:
    paper_id = database.insert_paper(
        title="Attention Is All You Need",
        author="Vaswani et al.",
        filename="attention.pdf",
        file_path="data/uploads/attention.pdf",
        file_hash="abc123hash",
        page_count=15,
        db_path=temp_db,
    )
    assert paper_id > 0

    fetched = database.get_paper(paper_id, db_path=temp_db)
    assert fetched is not None
    assert fetched["title"] == "Attention Is All You Need"
    assert fetched["page_count"] == 15

    by_hash = database.get_paper_by_hash("abc123hash", db_path=temp_db)
    assert by_hash is not None
    assert by_hash["id"] == paper_id

    with pytest.raises(sqlite3.IntegrityError):
        database.insert_paper(
            title="Duplicate Paper",
            filename="dup.pdf",
            file_path="data/uploads/dup.pdf",
            file_hash="abc123hash",
            page_count=10,
            db_path=temp_db,
        )

    assert len(database.list_papers(db_path=temp_db)) == 1


def test_chunk_page_ranges_and_model_filtered_retrieval(temp_db: Path) -> None:
    paper_id = database.insert_paper(
        title="Graph Neural Networks",
        filename="gnn.pdf",
        file_path="data/uploads/gnn.pdf",
        file_hash="gnn_hash",
        page_count=8,
        db_path=temp_db,
    )

    vec_a = np.ones(4, dtype=np.float32).tobytes()
    vec_b = np.zeros(4, dtype=np.float32).tobytes()

    chunk_ids = database.insert_chunks(
        [
            {
                "paper_id": paper_id,
                "chunk_index": 0,
                "start_page": 1,
                "end_page": 2,
                "text": "First chunk spanning pages 1 to 2.",
                "embedding": vec_a,
                "model_name": config.EMBEDDING_MODEL_NAME,
                "vector_dim": 4,
                "dtype": "float32",
            },
            {
                "paper_id": paper_id,
                "chunk_index": 1,
                "start_page": 3,
                "end_page": 3,
                "text": "Second chunk from a different model.",
                "embedding": vec_b,
                "model_name": "other-model",
                "vector_dim": 4,
                "dtype": "float32",
            },
        ],
        db_path=temp_db,
    )
    assert len(chunk_ids) == 2

    chunks = database.get_chunks_by_paper(paper_id, db_path=temp_db)
    assert len(chunks) == 2
    assert chunks[0]["start_page"] == 1
    assert chunks[0]["end_page"] == 2
    assert chunks[0]["vector_dim"] == 4
    assert chunks[0]["dtype"] == "float32"

    # Only chunks matching the requested model should be returned for search
    matching = database.get_all_embedded_chunks(
        model_name=config.EMBEDDING_MODEL_NAME, db_path=temp_db
    )
    assert len(matching) == 1
    assert matching[0]["chunk_index"] == 0
    assert matching[0]["paper_title"] == "Graph Neural Networks"


def test_keywords_and_cascade_delete(temp_db: Path) -> None:
    paper_id = database.insert_paper(
        title="Cascade Test Paper",
        filename="cascade.pdf",
        file_path="data/uploads/cascade.pdf",
        file_hash="cascade_hash",
        page_count=5,
        db_path=temp_db,
    )
    database.insert_chunks(
        [
            {
                "paper_id": paper_id,
                "chunk_index": 0,
                "start_page": 1,
                "end_page": 1,
                "text": "Sample text.",
            }
        ],
        db_path=temp_db,
    )
    database.insert_keywords(
        paper_id,
        [("knowledge graph", 0.91), ("transformers", 0.84)],
        db_path=temp_db,
    )

    kws = database.get_keywords_by_paper(paper_id, db_path=temp_db)
    assert [k["keyword"] for k in kws] == ["knowledge graph", "transformers"]

    assert database.delete_paper(paper_id, db_path=temp_db) is True
    assert database.get_paper(paper_id, db_path=temp_db) is None
    assert database.get_chunks_by_paper(paper_id, db_path=temp_db) == []
    assert database.get_keywords_by_paper(paper_id, db_path=temp_db) == []
