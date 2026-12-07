"""Library page: browse indexed papers and safely delete with confirmation."""

import streamlit as st

from core import pipeline
from ui.theme import render_empty_state


def render_library() -> None:
    """Render the indexed paper Library page."""
    st.title("Paper Library")
    st.caption("Inspect indexed papers and safely remove records (including chunks, keywords, and PDFs).")

    papers = pipeline.list_indexed_papers()
    if not papers:
        render_empty_state(
            "Your library is empty",
            "Upload research PDFs in 'Upload Papers' to populate your local library.",
        )
        return

    confirm_key = "confirm_delete_paper_id"
    if confirm_key not in st.session_state:
        st.session_state[confirm_key] = None

    for paper in papers:
        pid = int(paper["id"])
        with st.container():
            col_info, col_action = st.columns([4, 1])
            with col_info:
                author = paper.get("author") or "Unknown author"
                st.markdown(f"**{paper['title']}**")
                st.caption(
                    f"File: `{paper['filename']}` · Author: {author} · "
                    f"Pages: {paper['page_count']} · Chunks: {paper['chunk_count']} · "
                    f"Keywords: {paper['keyword_count']} · Indexed: {paper['created_at']}"
                )
            with col_action:
                if st.session_state[confirm_key] == pid:
                    if st.button("Confirm Delete", key=f"confirm_{pid}", type="primary"):
                        pipeline.remove_paper(pid)
                        st.session_state[confirm_key] = None
                        st.rerun()
                    if st.button("Cancel", key=f"cancel_{pid}"):
                        st.session_state[confirm_key] = None
                        st.rerun()
                else:
                    if st.button("Delete", key=f"del_{pid}"):
                        st.session_state[confirm_key] = pid
                        st.rerun()
            st.divider()
