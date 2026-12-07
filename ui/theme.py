"""Theme injection and shared HTML helpers for PaperGraph AI."""

import html
from pathlib import Path

import streamlit as st

from core import config

CSS_PATH = config.BASE_DIR / "assets" / "styles.css"


def apply_theme() -> None:
    """Inject the dark graphite CSS stylesheet into the Streamlit app."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_empty_state(title: str, message: str) -> None:
    """Render a styled empty-state panel."""
    safe_title = html.escape(title)
    safe_msg = html.escape(message)
    st.markdown(
        f"""
        <div class="pg-empty-state">
            <h4>{safe_title}</h4>
            <p>{safe_msg}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
