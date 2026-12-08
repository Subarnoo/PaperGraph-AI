"""Search view: research discovery interface with relevance scores and page citations."""

import html

import streamlit as st

from core import config, pipeline
from core.embedder import Embedder
from ui.theme import render_empty_state, render_page_header


def _format_page_range(start_page: int, end_page: int) -> str:
    if start_page == end_page:
        return f"p. {start_page}"
    return f"pp. {start_page}–{end_page}"


def render_search(embedder: Embedder, stats: dict[str, int] | None = None) -> None:
    """Render the Semantic Search workspace."""
    render_page_header(
        section="Discovery",
        title="Semantic Search",
        subtitle="Query indexed passages by meaning using normalized 384-dimensional cosine similarity.",
        stats=stats,
    )

    papers = pipeline.list_indexed_papers()
    if not papers:
        render_empty_state(
            "No indexed papers to search",
            "Upload at least one text-readable PDF in Upload before running semantic search.",
        )
        return

    filename_by_id = {int(p["id"]): str(p["filename"]) for p in papers}

    col_query, col_k = st.columns([5, 1])
    with col_query:
        query = st.text_input(
            "Search query",
            placeholder="Ask a research question or describe a concept...",
            label_visibility="collapsed",
        )
    with col_k:
        top_k = st.number_input(
            "Top K",
            min_value=1,
            max_value=20,
            value=config.DEFAULT_SEARCH_TOP_K,
            step=1,
            label_visibility="collapsed",
        )

    if not query.strip():
        render_empty_state(
            "Enter a query to search your collection",
            "Results return exact matching passages, cosine similarity scores, and source page ranges.",
        )
        return

    results = pipeline.search_papers(query=query, embedder=embedder, top_k=int(top_k))
    if not results:
        render_empty_state(
            "No matching passages found",
            "Try broader phrasing or index additional papers.",
        )
        return

    st.caption(f"{len(results)} ranked passage(s) returned")
    for rank, hit in enumerate(results, start=1):
        safe_title = html.escape(hit.paper_title)
        safe_file = html.escape(filename_by_id.get(hit.paper_id, "unknown.pdf"))
        safe_passage = html.escape(hit.matching_passage)
        page_label = _format_page_range(hit.start_page, hit.end_page)

        st.markdown(
            f"""
            <div class="pg-result-card">
                <div class="pg-result-head">
                    <div>
                        <div class="pg-result-title">{rank:02d} · {safe_title}</div>
                        <div class="pg-result-file">{safe_file}</div>
                    </div>
                    <div class="pg-result-badges">
                        <span class="pg-badge pg-badge-amber">score {hit.similarity_score:.3f}</span>
                        <span class="pg-badge pg-badge-teal">{page_label}</span>
                    </div>
                </div>
                <div class="pg-passage">{safe_passage}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
