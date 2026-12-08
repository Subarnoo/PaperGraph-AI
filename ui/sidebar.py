"""Custom Linear-style sidebar navigation, wordmark, and collection status."""

import streamlit as st

PAGES = [
    "Overview",
    "Upload",
    "Search",
    "Knowledge Graph",
    "Library",
]

_WORDMARK_SVG = """
<svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="1" y="1" width="26" height="26" rx="7" fill="#141820" stroke="rgba(255,255,255,0.12)"/>
  <line x1="8" y1="9" x2="20" y2="9" stroke="#2DD4BF" stroke-width="1.4" stroke-opacity="0.7"/>
  <line x1="8" y1="9" x2="14" y2="20" stroke="#E5A93C" stroke-width="1.4" stroke-opacity="0.8"/>
  <line x1="20" y1="9" x2="14" y2="20" stroke="#2DD4BF" stroke-width="1.4" stroke-opacity="0.7"/>
  <circle cx="8" cy="9" r="2.4" fill="#E5A93C"/>
  <circle cx="20" cy="9" r="2.2" fill="#2DD4BF"/>
  <circle cx="14" cy="20" r="2.4" fill="#F1F5F9"/>
</svg>
"""


def render_sidebar(stats: dict[str, int]) -> str:
    """Render the custom sidebar navigation and return the active page key."""
    if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGES:
        st.session_state["active_page"] = PAGES[0]

    with st.sidebar:
        st.markdown(
            f"""
            <div class="pg-wordmark">
                {_WORDMARK_SVG}
                <div>
                    <div class="pg-wordmark-text">Paper<span>Graph</span></div>
                    <div class="pg-wordmark-sub">Research Intelligence</div>
                </div>
            </div>
            <div class="pg-nav-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )

        active = st.session_state["active_page"]
        for page_name in PAGES:
            btn_type = "primary" if page_name == active else "secondary"
            if st.button(page_name, key=f"nav_{page_name}", type=btn_type, use_container_width=True):
                if st.session_state["active_page"] != page_name:
                    st.session_state["active_page"] = page_name
                    st.rerun()

        st.markdown(
            f"""
            <div class="pg-status-box">
                <div class="pg-status-title">Collection Status</div>
                <div class="pg-status-row"><span>Papers</span><span>{stats.get("total_papers", 0)}</span></div>
                <div class="pg-status-row"><span>Chunks</span><span>{stats.get("total_chunks", 0)}</span></div>
                <div class="pg-status-row"><span>Keywords</span><span>{stats.get("total_keywords", 0)}</span></div>
                <div class="pg-status-row"><span>Similarity edges</span><span>{stats.get("similarity_edges", 0)}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"]
