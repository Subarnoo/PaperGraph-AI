"""SQLite persistence layer for PaperGraph AI."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from core import config


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and dict-like row access."""
    target_path = Path(db_path) if db_path is not None else config.DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Initialise the SQLite schema if tables do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                author TEXT,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                file_hash TEXT NOT NULL UNIQUE,
                page_count INTEGER NOT NULL,
                doc_embedding BLOB,
                model_name TEXT,
                vector_dim INTEGER,
                dtype TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                start_page INTEGER NOT NULL,
                end_page INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB,
                model_name TEXT,
                vector_dim INTEGER,
                dtype TEXT,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE,
                UNIQUE (paper_id, chunk_index)
            );

            CREATE TABLE IF NOT EXISTS keywords (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL,
                keyword TEXT NOT NULL,
                score REAL NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE,
                UNIQUE (paper_id, keyword)
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_paper_id ON chunks(paper_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_model_name ON chunks(model_name);
            CREATE INDEX IF NOT EXISTS idx_keywords_paper_id ON keywords(paper_id);
            """
        )


def _conn_ctx(
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
):
    """Use an existing connection (without committing early) or open a new transaction."""
    return nullcontext(conn) if conn is not None else get_connection(db_path)


def insert_paper(
    title: str,
    filename: str,
    file_path: str,
    file_hash: str,
    page_count: int,
    author: str | None = None,
    doc_embedding: bytes | None = None,
    model_name: str | None = None,
    vector_dim: int | None = None,
    dtype: str | None = None,
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> int:
    """Insert a paper record and return its generated ID."""
    with _conn_ctx(db_path, conn) as active_conn:
        cursor = active_conn.execute(
            """
            INSERT INTO papers (
                title, author, filename, file_path, file_hash, page_count,
                doc_embedding, model_name, vector_dim, dtype
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                author,
                filename,
                file_path,
                file_hash,
                page_count,
                doc_embedding,
                model_name,
                vector_dim,
                dtype,
            ),
        )
        return int(cursor.lastrowid)


def get_paper(paper_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single paper by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return dict(row) if row else None


def get_paper_by_hash(file_hash: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a paper by its SHA-256 file hash."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM papers WHERE file_hash = ?", (file_hash,)).fetchone()
        return dict(row) if row else None


def list_papers(
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> list[dict[str, Any]]:
    """Return all stored papers ordered by newest first."""
    with _conn_ctx(db_path, conn) as active_conn:
        rows = active_conn.execute("SELECT * FROM papers ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def update_paper_embedding(
    paper_id: int,
    doc_embedding: bytes,
    model_name: str,
    vector_dim: int,
    dtype: str,
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> None:
    """Store or update the document-level embedding and its metadata for a paper."""
    with _conn_ctx(db_path, conn) as active_conn:
        active_conn.execute(
            """
            UPDATE papers
            SET doc_embedding = ?, model_name = ?, vector_dim = ?, dtype = ?
            WHERE id = ?
            """,
            (doc_embedding, model_name, vector_dim, dtype, paper_id),
        )


def delete_paper(paper_id: int, db_path: Path | None = None) -> bool:
    """Delete a paper (cascades to chunks and keywords). Returns True if a row was deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
        return cursor.rowcount > 0


def insert_chunks(
    chunks: list[dict[str, Any]],
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> list[int]:
    """Insert multiple chunk records for a paper and return their IDs."""
    if not chunks:
        return []
    inserted_ids: list[int] = []
    with _conn_ctx(db_path, conn) as active_conn:
        for chunk in chunks:
            cursor = active_conn.execute(
                """
                INSERT INTO chunks (
                    paper_id, chunk_index, start_page, end_page, text,
                    embedding, model_name, vector_dim, dtype
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["paper_id"],
                    chunk["chunk_index"],
                    chunk["start_page"],
                    chunk["end_page"],
                    chunk["text"],
                    chunk.get("embedding"),
                    chunk.get("model_name"),
                    chunk.get("vector_dim"),
                    chunk.get("dtype"),
                ),
            )
            inserted_ids.append(int(cursor.lastrowid))
    return inserted_ids


def get_chunks_by_paper(
    paper_id: int,
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> list[dict[str, Any]]:
    """Return all chunks for a given paper ordered by chunk_index."""
    with _conn_ctx(db_path, conn) as active_conn:
        rows = active_conn.execute(
            "SELECT * FROM chunks WHERE paper_id = ? ORDER BY chunk_index ASC",
            (paper_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_all_embedded_chunks(
    model_name: str,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return all chunks that have embeddings generated by the specified model."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.*, p.title AS paper_title, p.filename AS paper_filename
            FROM chunks c
            JOIN papers p ON c.paper_id = p.id
            WHERE c.embedding IS NOT NULL AND c.model_name = ?
            ORDER BY c.paper_id ASC, c.chunk_index ASC
            """,
            (model_name,),
        ).fetchall()
        return [dict(r) for r in rows]


def insert_keywords(
    paper_id: int,
    keywords: list[tuple[str, float]],
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> None:
    """Replace keywords for a paper with a new list of (keyword, score) pairs."""
    with _conn_ctx(db_path, conn) as active_conn:
        active_conn.execute("DELETE FROM keywords WHERE paper_id = ?", (paper_id,))
        active_conn.executemany(
            "INSERT INTO keywords (paper_id, keyword, score) VALUES (?, ?, ?)",
            [(paper_id, kw, float(score)) for kw, score in keywords],
        )


def get_keywords_by_paper(paper_id: int, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return keywords for a given paper ordered by descending score."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM keywords WHERE paper_id = ? ORDER BY score DESC",
            (paper_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_all_keywords(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all paper-keyword relationships."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT k.*, p.title AS paper_title
            FROM keywords k
            JOIN papers p ON k.paper_id = p.id
            ORDER BY k.paper_id ASC, k.score DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_collection_counts(db_path: Path | None = None) -> dict[str, int]:
    """Return total paper, chunk, and distinct keyword counts from SQLite."""
    with get_connection(db_path) as conn:
        papers_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        chunks_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        keywords_count = conn.execute("SELECT COUNT(DISTINCT keyword) FROM keywords").fetchone()[0]
        return {
            "total_papers": int(papers_count),
            "total_chunks": int(chunks_count),
            "total_keywords": int(keywords_count),
        }


def list_papers_with_counts(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all papers with chunk and keyword counts in a single SQL query."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.*,
                COALESCE(c.chunk_count, 0) AS chunk_count,
                COALESCE(k.keyword_count, 0) AS keyword_count
            FROM papers p
            LEFT JOIN (
                SELECT paper_id, COUNT(*) AS chunk_count
                FROM chunks
                GROUP BY paper_id
            ) c ON c.paper_id = p.id
            LEFT JOIN (
                SELECT paper_id, COUNT(*) AS keyword_count
                FROM keywords
                GROUP BY paper_id
            ) k ON k.paper_id = p.id
            ORDER BY p.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
