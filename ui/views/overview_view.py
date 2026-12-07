"""Overview page: welcome, KPI cards, recent papers table, and empty state."""

import pandas as pd
import streamlit as st

from core import pipeline
from ui.theme import render_empty_state


def render_overview(stats: dict[str, int]) -> None:
    """Render the Overview dashboard page."""
    st.title("PaperGraph AI")
    st.caption(
        "Research Paper Intelligence — local PDF extraction, semantic passage search, "
        "TF-IDF topic extraction, and knowledge graph exploration."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="pg-kpi-card pg-kpi-accent-amber">
                <div class="pg-kpi-label">Papers Indexed</div>
                <div class="pg-kpi-value">{stats.get("total_papers", 0)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="pg-kpi-card pg-kpi-accent-teal">
                <div class="pg-kpi-label">Text Chunks</div>
                <div class="pg-kpi-value">{stats.get("total_chunks", 0)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="pg-kpi-card pg-kpi-accent-amber">
                <div class="pg-kpi-label">Keywords Extracted</div>
                <div class="pg-kpi-value">{stats.get("total_keywords", 0)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="pg-kpi-card pg-kpi-accent-teal">
                <div class="pg-kpi-label">Similarity Edges</div>
                <div class="pg-kpi-value">{stats.get("similarity_edges", 0)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Recent Papers")
    papers = pipeline.list_indexed_papers()
    if not papers:
        render_empty_state(
            "No research papers indexed yet",
            "Go to 'Upload Papers' in the sidebar to upload one or more PDF files.",
        )
        return

    rows = [
        {
            "Title": p["title"],
            "Filename": p["filename"],
            "Pages": p["page_count"],
            "Chunks": p["chunk_count"],
            "Keywords": p["keyword_count"],
            "Indexed At": p["created_at"],
        }
        for p in papers[:10]
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
