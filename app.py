"""PaperGraph AI — Streamlit MVP entry point."""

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
    page_title="PaperGraph AI — Research Paper Intelligence",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Orchestrate theme, initial model loading, navigation, and views."""
    config.ensure_directories()
    database.init_db()
    apply_theme()

    embedder = ensure_model_ready()
    stats = pipeline.get_collection_stats()
    active_page = render_sidebar(stats)

    if active_page == "Overview":
        render_overview(stats)
    elif active_page == "Upload Papers":
        render_upload(embedder)
    elif active_page == "Semantic Search":
        render_search(embedder)
    elif active_page == "Knowledge Graph":
        render_knowledge_graph()
    elif active_page == "Library":
        render_library()


if __name__ == "__main__":
    main()
