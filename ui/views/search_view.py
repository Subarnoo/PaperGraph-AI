"""Semantic Search page: natural-language passage retrieval with page citations."""

import html

import streamlit as st

from core import config, pipeline
from core.embedder import Embedder
from ui.theme import render_empty_state


def _format_page_range(start_page: int, end_page: int) -> str:
    if start_page == end_page:
        return f"p. {start_page}"
    return f"pp. {start_page}–{end_page}"


def render_search(embedder: Embedder) -> None:
    """Render the Semantic Search page."""
    st.title("Semantic Search")
    st.caption("Search across indexed paper chunks by meaning using dense vector similarity.")

    papers = pipeline.list_indexed_papers()
    if not papers:
        render_empty_state(
            "No indexed papers to search",
            "Upload at least one text-readable PDF in 'Upload Papers' to enable semantic search.",
        )
        return

    filename_by_id = {int(p["id"]): str(p["filename"]) for p in papers}

    col_query, col_k = st.columns([4, 1])
    with col_query:
        query = st.text_input(
            "Research query",
            placeholder="e.g., how do graph neural networks aggregate neighbor features?",
        )
    with col_k:
        top_k = st.number_input(
            "Top K",
            min_value=1,
            max_value=20,
            value=config.DEFAULT_SEARCH_TOP_K,
            step=1,
        )

    if not query.strip():
        render_empty_state(
            "Enter a natural-language query",
            "Results are ranked by cosine similarity and linked back to their exact source page range.",
        )
        return

    results = pipeline.search_papers(query=query, embedder=embedder, top_k=int(top_k))
    if not results:
        render_empty_state(
            "No matching passages found",
            "Try rephrasing your query or indexing additional papers.",
        )
        return

    st.markdown(f"Showing **{len(results)}** ranked passage(s)")
    for rank, hit in enumerate(results, start=1):
        safe_title = html.escape(hit.paper_title)
        safe_file = html.escape(filename_by_id.get(hit.paper_id, "unknown.pdf"))
        safe_passage = html.escape(hit.matching_passage)
        page_label = _format_page_range(hit.start_page, hit.end_page)

        st.markdown(
            f"""
            <div class="pg-card">
                <div class="pg-card-title">{rank}. {safe_title}</div>
                <div class="pg-meta-row">
                    <span class="pg-badge pg-badge-amber">Similarity: {hit.similarity_score:.3f}</span>
                    <span class="pg-badge pg-badge-teal">{page_label}</span>
                    <span>File: {safe_file}</span>
                </div>
                <div class="pg-passage">{safe_passage}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
