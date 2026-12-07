"""Knowledge Graph page: interactive PyVis visualization of Papers, Keywords, and Similarity."""

from pyvis.network import Network
import streamlit as st
import streamlit.components.v1 as components

from core import config, pipeline
from ui.theme import render_empty_state


def build_pyvis_html(
    kg_result,
    show_keywords: bool = True,
) -> str:
    """Convert a GraphBuildResult's NetworkX graph into dark-graphite PyVis HTML."""
    net = Network(
        height="620px",
        width="100%",
        bgcolor="#0E1014",
        font_color="#F3F4F6",
        directed=False,
    )
    net.barnes_hut(
        gravity=-6500,
        central_gravity=0.25,
        spring_length=150,
        spring_strength=0.04,
        damping=0.12,
    )

    graph = kg_result.graph
    included_nodes: set[str] = set()

    for node_id, attrs in graph.nodes(data=True):
        node_type = attrs.get("node_type")
        if node_type == "paper":
            title = attrs.get("title", "Untitled")
            filename = attrs.get("filename", "")
            pages = attrs.get("page_count", 0)
            short_label = title if len(title) <= 32 else f"{title[:29]}..."
            net.add_node(
                node_id,
                label=short_label,
                title=f"Paper: {title}\nFile: {filename}\nPages: {pages}",
                color="#F59E0B",
                size=24,
                shape="dot",
            )
            included_nodes.add(node_id)
        elif node_type == "keyword" and show_keywords:
            kw = attrs.get("keyword", node_id)
            net.add_node(
                node_id,
                label=kw,
                title=f"Keyword: {kw}",
                color="#14B8A6",
                size=12,
                shape="dot",
            )
            included_nodes.add(node_id)

    for src, dst, attrs in graph.edges(data=True):
        if src not in included_nodes or dst not in included_nodes:
            continue
        rel = attrs.get("relationship", "")
        if rel == "SIMILAR_TO":
            sim = attrs.get("similarity", 0.0)
            net.add_edge(
                src,
                dst,
                label=f"{sim:.2f}",
                title=f"SIMILAR_TO ({sim:.4f})",
                color="#F59E0B",
                width=max(1.5, float(sim) * 4.0),
            )
        elif rel == "PAPER_HAS_KEYWORD":
            score = attrs.get("score", 0.0)
            net.add_edge(
                src,
                dst,
                title=f"PAPER_HAS_KEYWORD (TF-IDF: {score:.3f})",
                color="rgba(20, 184, 166, 0.45)",
                width=1.0,
            )

    return net.generate_html()


def render_knowledge_graph() -> None:
    """Render the interactive Knowledge Graph page."""
    st.title("Knowledge Graph")
    st.caption(
        "Explore PAPER_HAS_KEYWORD (teal) and SIMILAR_TO (amber) relationships across your collection."
    )

    col_thresh, col_kw = st.columns([3, 1])
    with col_thresh:
        threshold = st.slider(
            "SIMILAR_TO cosine similarity threshold",
            min_value=0.10,
            max_value=0.95,
            value=config.SIMILARITY_THRESHOLD,
            step=0.05,
        )
    with col_kw:
        show_keywords = st.checkbox("Show keyword nodes", value=True)

    kg = pipeline.get_knowledge_graph(similarity_threshold=float(threshold))
    if kg.status == "empty" or kg.paper_count == 0:
        render_empty_state(
            "Knowledge graph is empty",
            "Upload research PDFs in 'Upload Papers' to generate Paper and Keyword nodes.",
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Paper Nodes", kg.paper_count)
    c2.metric("Keyword Nodes", kg.keyword_count if show_keywords else 0)
    c3.metric("SIMILAR_TO Edges", kg.similarity_edge_count)
    c4.metric("PAPER_HAS_KEYWORD Edges", kg.keyword_edge_count if show_keywords else 0)

    graph_html = build_pyvis_html(kg, show_keywords=show_keywords)
    components.html(graph_html, height=640, scrolling=False)
