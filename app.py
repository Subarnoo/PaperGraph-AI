"""PaperGraph AI — Streamlit entry point."""

import streamlit as st

from core import config, database, pipeline
from ui.sidebar import render_sidebar
from ui.splash import ensure_model_ready
from ui.theme import apply_theme
from ui.views.graph_view import render_knowledge_graph
from ui.views.library_view import render_library
from ui.views.overview_view import render_overview
from ui.views.search_view import render_search
from ui.views.upload_view import render_upload

st.set_page_config(
    page_title="PaperGraph AI — Research Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Orchestrate theme, one-time DB init, navigation, and lazy model loading."""
    if not st.session_state.get("db_initialized", False):
        config.ensure_directories()
        database.init_db()
        st.session_state["db_initialized"] = True

    apply_theme()

    stats = pipeline.get_collection_stats(include_similarity_edges=False)
    active_page = render_sidebar(stats)

    if active_page == "Overview":
        render_overview(stats)
    elif active_page == "Upload":
        embedder = ensure_model_ready()
        render_upload(embedder, stats)
    elif active_page == "Search":
        embedder = ensure_model_ready()
        render_search(embedder, stats)
    elif active_page == "Knowledge Graph":
        render_knowledge_graph(stats)
    elif active_page == "Library":
        render_library(stats)


if __name__ == "__main__":
    main()
