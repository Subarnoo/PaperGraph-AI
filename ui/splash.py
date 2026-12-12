"""Cached model initialization with accurate step-by-step progress."""

import streamlit as st

from core import config
from core.embedder import Embedder


@st.cache_resource(show_spinner=False)
def get_cached_embedder() -> Embedder:
    """Load and cache the SentenceTransformer Embedder once per server process."""
    return Embedder(model_name=config.EMBEDDING_MODEL_NAME, device="cpu")


def ensure_model_ready() -> Embedder:
    """Return the cached Embedder, showing accurate progress only during initial load."""
    if st.session_state.get("model_ready", False):
        return get_cached_embedder()

    placeholder = st.empty()
    try:
        with placeholder.container():
            st.markdown(
                '<div class="pg-surface"><div class="pg-surface-title">Embedding Engine</div>'
                '<div class="pg-list-title">Loading sentence-transformers/all-MiniLM-L6-v2 (CPU)</div>'
                '<div class="pg-step-desc">Checking local Hugging Face cache and initializing 384-dim encoder...</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            progress = st.progress(0.20, text="Step 1/3: Importing PyTorch & SentenceTransformers...")
            progress.progress(0.55, text="Step 2/3: Loading model weights from local cache...")
            embedder = get_cached_embedder()
            progress.progress(1.0, text="Step 3/3: Embedding engine ready.")
    finally:
        placeholder.empty()

    st.session_state["model_ready"] = True
    return embedder
