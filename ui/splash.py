"""Cached model initialization and spider-web loading animation."""

import streamlit as st
import streamlit.components.v1 as components

from core import config
from core.embedder import Embedder

LOADER_HTML_PATH = config.BASE_DIR / "assets" / "spider_web_loader.html"


@st.cache_resource(show_spinner=False)
def get_cached_embedder() -> Embedder:
    """Load and cache the SentenceTransformer Embedder once across reruns."""
    return Embedder(model_name=config.EMBEDDING_MODEL_NAME, device="cpu")


def ensure_model_ready() -> Embedder:
    """Load the embedding model, showing the spider-web loader only on initial load."""
    if st.session_state.get("model_ready", False):
        return get_cached_embedder()

    placeholder = st.empty()
    try:
        if LOADER_HTML_PATH.exists():
            loader_html = LOADER_HTML_PATH.read_text(encoding="utf-8")
            with placeholder.container():
                components.html(loader_html, height=680, scrolling=False)
            embedder = get_cached_embedder()
        else:
            with st.spinner("Initializing PaperGraph AI embedding engine..."):
                embedder = get_cached_embedder()
    finally:
        placeholder.empty()

    st.session_state["model_ready"] = True
    return embedder
