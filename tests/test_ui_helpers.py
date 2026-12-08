"""Unit tests for UI helpers and pipeline UI-facade functions."""

from pathlib import Path

import pymupdf
import numpy as np

from core import config, database, pipeline
from core.embedder import Embedder, l2_normalize
from ui.views.graph_view import build_pyvis_html
from ui.views.search_view import _format_page_range
from ui.views.upload_view import _format_size


class MockUIModel:
    max_seq_length = 256

    def get_embedding_dimension(self) -> int:
        return 8

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vecs = np.ones((len(sentences), 8), dtype=np.float32)
        return l2_normalize(vecs) if normalize_embeddings else vecs


def _make_pdf(text: str, title: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


def test_collection_stats_list_and_remove_paper(tmp_path: Path) -> None:
    db_path = tmp_path / "ui_facade.db"
    uploads_dir = tmp_path / "uploads"
    embedder = Embedder(
        model_name=config.EMBEDDING_MODEL_NAME,
        device="cpu",
        model=MockUIModel(),
    )

    empty_stats = pipeline.get_collection_stats(db_path=db_path)
    assert empty_stats == {
        "total_papers": 0,
        "total_chunks": 0,
        "total_keywords": 0,
        "similarity_edges": 0,
    }

    pdf = _make_pdf(
        "Knowledge graphs and semantic search help researchers explore scientific papers.",
        title="UI Test Paper",
    )
    res = pipeline.ingest_pdf_bytes(
        pdf, "ui_test.pdf", embedder=embedder, db_path=db_path, uploads_dir=uploads_dir
    )
    assert res.status == "ingested"

    stats = pipeline.get_collection_stats(db_path=db_path)
    assert stats["total_papers"] == 1
    assert stats["total_chunks"] == 1
    assert stats["total_keywords"] > 0

    papers = pipeline.list_indexed_papers(db_path=db_path)
    assert len(papers) == 1
    assert papers[0]["title"] == "UI Test Paper"
    assert papers[0]["chunk_count"] == 1

    assert pipeline.remove_paper(res.paper_id, db_path=db_path) is True
    assert pipeline.list_indexed_papers(db_path=db_path) == []
    assert list(uploads_dir.iterdir()) == []


def test_pyvis_html_and_formatting_helpers(tmp_path: Path) -> None:
    db_path = tmp_path / "pyvis.db"
    uploads_dir = tmp_path / "uploads"
    embedder = Embedder(
        model_name=config.EMBEDDING_MODEL_NAME,
        device="cpu",
        model=MockUIModel(),
    )
    pdf = _make_pdf(
        "Graph neural networks and semantic embeddings enable knowledge graph discovery.",
        title="PyVis Paper",
    )
    pipeline.ingest_pdf_bytes(
        pdf, "pyvis.pdf", embedder=embedder, db_path=db_path, uploads_dir=uploads_dir
    )

    kg = pipeline.get_knowledge_graph(expected_dim=8, db_path=db_path)
    html_str = build_pyvis_html(kg, show_keywords=True)
    assert "PyVis Paper" in html_str
    assert "#0E1014" in html_str

    assert _format_page_range(3, 3) == "p. 3"
    assert _format_page_range(2, 4) == "pp. 2–4"
    assert _format_size(500) == "500 B"
    assert _format_size(2048) == "2.0 KB"
