"""Library view: research document index with metadata and safe deletion."""

import html

import streamlit as st

from core import pipeline
from ui.theme import render_empty_state, render_page_header


def render_library(stats: dict[str, int] | None = None) -> None:
    """Render the Paper Library workspace."""
    render_page_header(
        section="Archive",
        title="Document Library",
        subtitle="Manage indexed research papers, inspect metadata, or safely remove documents.",
        stats=stats,
    )

    papers = pipeline.list_indexed_papers()
    if not papers:
        render_empty_state(
            "Your library is empty",
            "Upload research PDFs in Upload to populate your local document index.",
        )
        return

    confirm_key = "confirm_delete_paper_id"
    if confirm_key not in st.session_state:
        st.session_state[confirm_key] = None

    for paper in papers:
        pid = int(paper["id"])
        safe_title = html.escape(str(paper["title"]))
        safe_file = html.escape(str(paper["filename"]))
        safe_author = html.escape(str(paper.get("author") or "Author not specified"))

        col_info, col_action = st.columns([5, 1.4])
        with col_info:
            st.markdown(
                f"""
                <div class="pg-surface" style="margin-bottom: 0.65rem; padding: 0.95rem 1.15rem;">
                    <div class="pg-list-title">{safe_title}</div>
                    <div class="pg-list-meta" style="margin-bottom: 0.45rem;">{safe_author} · {safe_file} · Indexed {paper['created_at']}</div>
                    <div style="display:flex; gap:0.45rem; flex-wrap:wrap;">
                        <span class="pg-badge pg-badge-muted">{paper['page_count']} pages</span>
                        <span class="pg-badge pg-badge-muted">{paper['chunk_count']} chunks</span>
                        <span class="pg-badge pg-badge-teal">{paper['keyword_count']} keywords</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_action:
            st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
            if st.session_state[confirm_key] == pid:
                if st.button("Confirm", key=f"confirm_{pid}", type="primary", use_container_width=True):
                    pipeline.remove_paper(pid)
                    st.session_state[confirm_key] = None
                    st.rerun()
                if st.button("Cancel", key=f"cancel_{pid}", use_container_width=True):
                    st.session_state[confirm_key] = None
                    st.rerun()
            else:
                if st.button("Remove", key=f"del_{pid}", use_container_width=True):
                    st.session_state[confirm_key] = pid
                    st.rerun()
