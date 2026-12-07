"""Knowledge graph construction using NetworkX, TF-IDF keywords, and document embeddings."""

from dataclasses import dataclass
from pathlib import Path
import sqlite3

import networkx as nx
import numpy as np

from core import config, database, preprocessor
from core.embedder import deserialize_vector


@dataclass(frozen=True)
class GraphBuildResult:
    """Structured output from building the PaperGraph knowledge graph."""

    graph: nx.Graph
    paper_count: int
    keyword_count: int
    similarity_edge_count: int
    keyword_edge_count: int
    status: str  # "ok" or "empty"


def refresh_corpus_keywords(
    top_k: int = config.TOP_K_KEYWORDS,
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> dict[int, list[tuple[str, float]]]:
    """Recompute TF-IDF keywords across all stored papers and persist them in SQLite."""
    papers = database.list_papers(db_path=db_path, conn=conn)
    if not papers:
        return {}

    paper_ids: list[int] = []
    documents: list[str] = []

    for paper in papers:
        pid = int(paper["id"])
        chunks = database.get_chunks_by_paper(pid, db_path=db_path, conn=conn)
        full_text = " ".join(c["text"] for c in chunks)
        paper_ids.append(pid)
        documents.append(full_text)

    extracted = preprocessor.extract_tfidf_keywords(documents, top_k=top_k)
    result: dict[int, list[tuple[str, float]]] = {}

    for pid, kw_list in zip(paper_ids, extracted):
        database.insert_keywords(pid, kw_list, db_path=db_path, conn=conn)
        result[pid] = kw_list

    return result


def build_knowledge_graph(
    model_name: str = config.EMBEDDING_MODEL_NAME,
    similarity_threshold: float = config.SIMILARITY_THRESHOLD,
    expected_dim: int = config.EMBEDDING_DIM,
    db_path: Path | None = None,
) -> GraphBuildResult:
    """Build an undirected NetworkX knowledge graph with Paper and Keyword nodes.

    Relationships:
        - PAPER_HAS_KEYWORD: connects a Paper node to its TF-IDF Keyword nodes.
        - SIMILAR_TO: connects two Paper nodes whose document-level cosine similarity
          (from matching `model_name` embeddings) meets or exceeds `similarity_threshold`.
    """
    papers = database.list_papers(db_path=db_path)
    graph = nx.Graph()

    if not papers:
        return GraphBuildResult(
            graph=graph,
            paper_count=0,
            keyword_count=0,
            similarity_edge_count=0,
            keyword_edge_count=0,
            status="empty",
        )

    # 1. Add Paper nodes
    for paper in papers:
        pid = int(paper["id"])
        graph.add_node(
            f"paper:{pid}",
            node_type="paper",
            paper_id=pid,
            title=str(paper["title"]),
            label=str(paper["title"]),
            filename=str(paper["filename"]),
            page_count=int(paper["page_count"]),
        )

    # 2. Add Keyword nodes and PAPER_HAS_KEYWORD edges
    all_keywords = database.get_all_keywords(db_path=db_path)
    keyword_nodes: set[str] = set()
    keyword_edge_count = 0

    for kw_row in all_keywords:
        pid = int(kw_row["paper_id"])
        kw_text = str(kw_row["keyword"])
        paper_node = f"paper:{pid}"
        kw_node = f"kw:{kw_text}"

        if paper_node not in graph:
            continue

        if kw_node not in graph:
            graph.add_node(
                kw_node,
                node_type="keyword",
                keyword=kw_text,
                label=kw_text,
            )
            keyword_nodes.add(kw_node)

        graph.add_edge(
            paper_node,
            kw_node,
            relationship="PAPER_HAS_KEYWORD",
            score=float(kw_row["score"]),
        )
        keyword_edge_count += 1

    # 3. Add SIMILAR_TO edges between papers with compatible document embeddings
    valid_paper_ids: list[int] = []
    doc_vectors: list[np.ndarray] = []

    for paper in papers:
        blob = paper.get("doc_embedding")
        if blob is None or paper.get("model_name") != model_name:
            continue
        try:
            vec = deserialize_vector(
                blob=blob,
                expected_dim=expected_dim,
                expected_dtype=config.EMBEDDING_DTYPE,
                expected_model=model_name,
                actual_model=paper.get("model_name"),
                actual_dtype=paper.get("dtype"),
            )
        except (ValueError, TypeError):
            continue

        valid_paper_ids.append(int(paper["id"]))
        doc_vectors.append(vec)

    similarity_edge_count = 0
    if len(doc_vectors) >= 2:
        matrix = np.vstack(doc_vectors)
        sim_matrix = matrix @ matrix.T

        for i in range(len(valid_paper_ids)):
            for j in range(i + 1, len(valid_paper_ids)):
                sim_score = float(sim_matrix[i, j])
                if sim_score >= similarity_threshold:
                    graph.add_edge(
                        f"paper:{valid_paper_ids[i]}",
                        f"paper:{valid_paper_ids[j]}",
                        relationship="SIMILAR_TO",
                        similarity=round(sim_score, 4),
                    )
                    similarity_edge_count += 1

    return GraphBuildResult(
        graph=graph,
        paper_count=len(papers),
        keyword_count=len(keyword_nodes),
        similarity_edge_count=similarity_edge_count,
        keyword_edge_count=keyword_edge_count,
        status="ok",
    )
