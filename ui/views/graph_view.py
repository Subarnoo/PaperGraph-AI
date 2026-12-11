"""Knowledge Graph view: signature interactive PyVis network workspace."""

from pyvis.network import Network
import streamlit as st
import streamlit.components.v1 as components

from core import config, pipeline
from ui.theme import render_empty_state, render_page_header


def build_pyvis_html(
    kg_result,
    show_keywords: bool = True,
    height: str = "640px",
) -> str:
    """Convert a GraphBuildResult's NetworkX graph into dark-graphite PyVis HTML."""
    net = Network(
        height=height,
        width="100%",
        bgcolor="#0E1014",
        font_color="#E2E8F0",
        directed=False,
    )
    net.barnes_hut(
        gravity=-7000,
        central_gravity=0.28,
        spring_length=155,
        spring_strength=0.04,
        damping=0.14,
    )

    graph = kg_result.graph
    included_nodes: set[str] = set()

    for node_id, attrs in graph.nodes(data=True):
        node_type = attrs.get("node_type")
        if node_type == "paper":
            title = attrs.get("title", "Untitled")
            filename = attrs.get("filename", "")
            pages = attrs.get("page_count", 0)
            short_label = title if len(title) <= 30 else f"{title[:27]}..."
            net.add_node(
                node_id,
                label=short_label,
                title=f"Paper: {title}\nFile: {filename}\nPages: {pages}",
                color={"background": "#E5A93C", "border": "#F3C66F"},
                size=24,
                shape="dot",
                font={"size": 13, "face": "Inter, Segoe UI, sans-serif"},
            )
            included_nodes.add(node_id)
        elif node_type == "keyword" and show_keywords:
            kw = attrs.get("keyword", node_id)
            net.add_node(
                node_id,
                label=kw,
                title=f"Keyword: {kw}",
                color={"background": "#2DD4BF", "border": "#5EEAD4"},
                size=11,
                shape="dot",
                font={"size": 11, "face": "Inter, Segoe UI, sans-serif", "color": "#94A3B8"},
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
                color="#E5A93C",
                width=max(1.5, float(sim) * 3.8),
                font={"size": 10, "color": "#E5A93C", "strokeWidth": 0},
            )
        elif rel == "PAPER_HAS_KEYWORD":
            score = attrs.get("score", 0.0)
            net.add_edge(
                src,
                dst,
                title=f"PAPER_HAS_KEYWORD (TF-IDF: {score:.3f})",
                color="rgba(45, 212, 191, 0.35)",
                width=1.0,
            )

    raw_html = net.generate_html()
    dark_override = (
        "<style>"
        "html, body { margin:0; padding:0; background:#0E1014 !important; overflow:hidden; }"
        ".card, #mynetwork { border:none !important; background:#0E1014 !important; box-shadow:none !important; }"
        "</style></head>"
    )
    return raw_html.replace("</head>", dark_override, 1)


def render_knowledge_graph(stats: dict[str, int] | None = None) -> None:
    """Render the signature Knowledge Graph workspace."""
    render_page_header(
        section="Topology",
        title="Knowledge Graph",
        subtitle="Inspect PAPER_HAS_KEYWORD links and SIMILAR_TO paper relationships from your actual NetworkX index.",
        stats=stats,
    )

    c_thresh, c_kw, c_meta = st.columns([3, 2, 3])
    with c_thresh:
        threshold = st.slider(
            "SIMILAR_TO threshold",
            min_value=0.10,
            max_value=0.95,
            value=config.SIMILARITY_THRESHOLD,
            step=0.05,
        )
    with c_kw:
        st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
        show_keywords = st.checkbox("Show keywords", value=True)

    kg = pipeline.get_knowledge_graph(similarity_threshold=float(threshold))
    if kg.status == "empty" or kg.paper_count == 0:
        render_empty_state(
            "Knowledge graph is empty",
            "Upload research PDFs in Upload to generate Paper and Keyword nodes.",
        )
        return

    with c_meta:
        kw_nodes = kg.keyword_count if show_keywords else 0
        kw_edges = kg.keyword_edge_count if show_keywords else 0
        st.markdown(
            f"""
            <div style="display:flex; gap:0.5rem; justify-content:flex-end; padding-top:1.45rem; flex-wrap:wrap;">
                <span class="pg-badge pg-badge-amber">{kg.paper_count} papers</span>
                <span class="pg-badge pg-badge-teal">{kw_nodes} keywords</span>
                <span class="pg-badge pg-badge-muted">{kg.similarity_edge_count} SIMILAR_TO</span>
                <span class="pg-badge pg-badge-muted">{kw_edges} HAS_KEYWORD</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    graph_html = build_pyvis_html(kg, show_keywords=show_keywords, height="640px")
    components.html(graph_html, height=655, scrolling=False)

    st.markdown(
        """
        <div class="pg-legend-bar">
            <span><span class="pg-dot" style="background:#E5A93C;"></span>Paper node &amp; SIMILAR_TO edge</span>
            <span><span class="pg-dot" style="background:#2DD4BF;"></span>Keyword node &amp; PAPER_HAS_KEYWORD edge</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
