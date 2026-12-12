"""Overview page: intentional onboarding when empty, research hub & network preview when populated."""

import html

import streamlit as st

from core import pipeline
from ui.theme import render_page_header

_PIPELINE_DIAGRAM_HTML = """
<div class="pg-surface">
    <div class="pg-surface-title">Pipeline Architecture</div>
    <div class="pg-step-item">
        <span class="pg-step-num">01</span>
        <div>
            <div class="pg-list-title">Extract &amp; Page-Track</div>
            <div class="pg-step-desc">PyMuPDF extracts text page-by-page, detects scanned PDFs, and chunks into 160-word overlapping spans with exact page ranges.</div>
        </div>
    </div>
    <div class="pg-step-item">
        <span class="pg-step-num">02</span>
        <div>
            <div class="pg-list-title">Embed &amp; Persist Locally</div>
            <div class="pg-step-desc">all-MiniLM-L6-v2 encodes normalized 384-dim float32 vectors into SQLite with model metadata and SHA-256 deduplication.</div>
        </div>
    </div>
    <div class="pg-step-item" style="margin-bottom: 0;">
        <span class="pg-step-num">03</span>
        <div>
            <div class="pg-list-title">Search &amp; Map Relationships</div>
            <div class="pg-step-desc">Cosine similarity ranks matching passages while TF-IDF keywords and document vectors build your NetworkX knowledge graph.</div>
        </div>
    </div>
</div>
"""


def render_overview(stats: dict[str, int]) -> None:
    """Render the Overview workspace."""
    render_page_header(
        section="Workspace",
        title="Research Overview",
        subtitle="Local PDF intelligence, semantic passage retrieval, and paper-keyword network mapping.",
        stats=stats,
    )

    papers = pipeline.list_indexed_papers()
    if not papers:
        col_left, col_right = st.columns(2, gap="medium")
        with col_left:
            st.markdown(
                """
                <div class="pg-surface">
                    <div class="pg-surface-title">Getting Started</div>
                    <h2 class="pg-hero-title">Build a local knowledge graph from your research PDFs.</h2>
                    <p class="pg-hero-copy">
                        Your local index is empty. Upload one or more academic PDFs to extract
                        page-cited passages, compute semantic embeddings, and map shared
                        keywords and document similarity.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Upload First Papers", type="primary"):
                st.session_state["active_page"] = "Upload"
                st.rerun()
        with col_right:
            st.markdown(_PIPELINE_DIAGRAM_HTML, unsafe_allow_html=True)
        return

    col_main, col_side = st.columns([7, 5], gap="large")

    with col_main:
        q1, q2, q3 = st.columns(3)
        with q1:
            if st.button("Upload", use_container_width=True, type="primary"):
                st.session_state["active_page"] = "Upload"
                st.rerun()
        with q2:
            if st.button("Search", use_container_width=True):
                st.session_state["active_page"] = "Search"
                st.rerun()
        with q3:
            if st.button("Graph", use_container_width=True):
                st.session_state["active_page"] = "Knowledge Graph"
                st.rerun()

        rows_html = []
        for p in papers[:6]:
            safe_title = html.escape(str(p["title"]))
            safe_file = html.escape(str(p["filename"]))
            rows_html.append(
                f'<div class="pg-list-row">'
                f'<div><div class="pg-list-title">{safe_title}</div>'
                f'<div class="pg-list-meta">{safe_file} · {p["page_count"]} pp · {p["chunk_count"]} chunks</div></div>'
                f'<span class="pg-badge pg-badge-teal">{p["keyword_count"]} kw</span>'
                f'</div>'
            )
        st.markdown(
            f'<div class="pg-surface" style="margin-top: 0.75rem;">'
            f'<div class="pg-surface-title">Recent Research</div>'
            f'{"".join(rows_html)}'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_side:
        st.markdown(
            f'<div class="pg-surface">'
            f'<div class="pg-surface-title">Collection Overview</div>'
            f'<div class="pg-stat-strip">'
            f'<div class="pg-stat-cell"><div class="pg-stat-cell-label">Papers</div><div class="pg-stat-cell-val">{stats.get("total_papers", 0)}</div></div>'
            f'<div class="pg-stat-cell"><div class="pg-stat-cell-label">Chunks</div><div class="pg-stat-cell-val">{stats.get("total_chunks", 0)}</div></div>'
            f'<div class="pg-stat-cell"><div class="pg-stat-cell-label">Keywords</div><div class="pg-stat-cell-val">{stats.get("total_keywords", 0)}</div></div>'
            f'<div class="pg-stat-cell"><div class="pg-stat-cell-label">Index Status</div><div class="pg-stat-cell-val" style="font-size:0.95rem;color:var(--pg-teal);">Ready</div></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="pg-surface">'
            '<div class="pg-surface-title">Knowledge Network</div>'
            '<p class="pg-step-desc">Graph topology loads on demand when you open the Knowledge Graph workspace to keep startup instant.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Knowledge Graph", use_container_width=True):
            st.session_state["active_page"] = "Knowledge Graph"
            st.rerun()
