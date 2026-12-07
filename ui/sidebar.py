"""Sidebar branding, navigation, and live collection statistics."""

import streamlit as st

PAGES = [
    "Overview",
    "Upload Papers",
    "Semantic Search",
    "Knowledge Graph",
    "Library",
]


def render_sidebar(stats: dict[str, int]) -> str:
    """Render the navigation sidebar and return the selected page name."""
    with st.sidebar:
        st.markdown(
            """
            <div class="pg-brand">
                <p class="pg-brand-title">Paper<span class="pg-brand-accent">Graph</span> AI</p>
                <p class="pg-brand-sub">Research Paper Intelligence</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "active_page" not in st.session_state:
            st.session_state["active_page"] = PAGES[0]

        selected = st.radio(
            "Navigation",
            options=PAGES,
            index=PAGES.index(st.session_state["active_page"]),
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = selected

        st.markdown(
            f"""
            <div class="pg-sidebar-stats">
                <div class="pg-sidebar-stat-row">
                    <span>Total papers</span>
                    <strong>{stats.get("total_papers", 0)}</strong>
                </div>
                <div class="pg-sidebar-stat-row">
                    <span>Total chunks</span>
                    <strong>{stats.get("total_chunks", 0)}</strong>
                </div>
                <div class="pg-sidebar-stat-row">
                    <span>Total keywords</span>
                    <strong>{stats.get("total_keywords", 0)}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
