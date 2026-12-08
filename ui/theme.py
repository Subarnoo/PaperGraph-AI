"""Theme injection and shared layout primitives for PaperGraph AI."""

import html

import streamlit as st

from core import config

CSS_PATH = config.BASE_DIR / "assets" / "styles.css"


def apply_theme() -> None:
    """Inject the dark graphite CSS stylesheet into the Streamlit app."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_header(
    section: str,
    title: str,
    subtitle: str,
    stats: dict[str, int] | None = None,
) -> None:
    """Render a compact Linear-style contextual page header."""
    pill_html = ""
    if stats is not None:
        papers = stats.get("total_papers", 0)
        chunks = stats.get("total_chunks", 0)
        pill_html = f'<div class="pg-header-pill">{papers} papers · {chunks} chunks</div>'

    st.markdown(
        f"""
        <div class="pg-page-header">
            <div>
                <div class="pg-breadcrumb">{html.escape(section)}</div>
                <h1 class="pg-page-title">{html.escape(title)}</h1>
                <p class="pg-page-sub">{html.escape(subtitle)}</p>
            </div>
            {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a restrained empty-state panel."""
    st.markdown(
        f"""
        <div class="pg-empty-box">
            <h4>{html.escape(title)}</h4>
            <p>{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
