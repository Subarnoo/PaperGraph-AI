"""Knowledge Graph view: interactive PyVis network workspace and node inspector."""

import html
import json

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
    """Convert a GraphBuildResult's NetworkX graph into Void Graphite PyVis HTML."""
    net = Network(
        height=height,
        width="100%",
        bgcolor="#07090C",
        font_color="#F1F5F9",
        directed=False,
    )
    net.set_options(
        json.dumps(
            {
                "physics": {
                    "barnesHut": {
                        "gravitationalConstant": -7000,
                        "centralGravity": 0.28,
                        "springLength": 155,
                        "springConstant": 0.04,
                        "damping": 0.14,
                    }
                },
                "interaction": {
                    "hover": True,
                    "tooltipDelay": 100,
                    "navigationButtons": False,
                },
                "nodes": {"borderWidth": 1.5, "borderWidthSelected": 3},
                "edges": {"smooth": {"type": "continuous"}},
            }
        )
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
                color={
                    "background": "#E5A93C",
                    "border": "#F3C66F",
                    "highlight": {"background": "#F0B952", "border": "#FFFFFF"},
                },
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
                color={
                    "background": "#2DD4BF",
                    "border": "#5EEAD4",
                    "highlight": {"background": "#5EEAD4", "border": "#FFFFFF"},
                },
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
                color={"color": "#E5A93C", "highlight": "#FDE68A"},
                width=max(1.5, float(sim) * 3.8),
                font={"size": 10, "color": "#E5A93C", "strokeWidth": 0},
            )
        elif rel == "PAPER_HAS_KEYWORD":
            score = attrs.get("score", 0.0)
            net.add_edge(
                src,
                dst,
                title=f"PAPER_HAS_KEYWORD (TF-IDF: {score:.3f})",
                color={"color": "rgba(45, 212, 191, 0.35)", "highlight": "#2DD4BF"},
                width=1.0,
            )

    raw_html = net.generate_html()
    dark_override = (
        "<style>"
        "html, body { margin:0; padding:0; background:#07090C !important; overflow:hidden; }"
        ".card, #mynetwork { border:none !important; background:#07090C !important; box-shadow:none !important; }"
        "</style></head>"
    )
    return raw_html.replace("</head>", dark_override, 1)


def _render_paper_inspector(graph) -> None:
    """Render a native Streamlit inspector for any Paper node in the NetworkX graph."""
    paper_nodes = [
        (nid, attrs)
        for nid, attrs in graph.nodes(data=True)
        if attrs.get("node_type") == "paper"
    ]
    if not paper_nodes:
        return

    options = {nid: f"{attrs.get('title', nid)} ({attrs.get('filename', '')})" for nid, attrs in paper_nodes}
    selected_id = st.selectbox(
        "Inspect paper connections",
        options=list(options.keys()),
        format_func=lambda nid: options[nid],
    )

    attrs = graph.nodes[selected_id]
    keywords = []
    similar_papers = []
    for neighbor in graph.neighbors(selected_id):
        edge = graph.get_edge_data(selected_id, neighbor) or {}
        rel = edge.get("relationship")
        if rel == "PAPER_HAS_KEYWORD":
            kw = graph.nodes[neighbor].get("keyword", neighbor)
            keywords.append((kw, float(edge.get("score", 0.0))))
        elif rel == "SIMILAR_TO":
            other_title = graph.nodes[neighbor].get("title", neighbor)
            similar_papers.append((other_title, float(edge.get("similarity", 0.0))))

    keywords.sort(key=lambda x: x[1], reverse=True)
    similar_papers.sort(key=lambda x: x[1], reverse=True)

    col_kw, col_sim = st.columns(2, gap="medium")
    with col_kw:
        kw_badges = "".join(
            f'<span class="pg-badge pg-badge-teal" style="margin:0.15rem;">{html.escape(k)} · {s:.2f}</span>'
            for k, s in keywords
        ) or '<span class="pg-list-meta">No keywords extracted</span>'
        st.markdown(
            f'<div class="pg-surface"><div class="pg-surface-title">PAPER_HAS_KEYWORD ({len(keywords)})</div>'
            f'<div>{kw_badges}</div></div>',
            unsafe_allow_html=True,
        )
    with col_sim:
        sim_rows = "".join(
            f'<div class="pg-list-row"><span class="pg-list-title">{html.escape(t)}</span>'
            f'<span class="pg-badge pg-badge-amber">{s:.3f}</span></div>'
            for t, s in similar_papers
        ) or '<div class="pg-list-meta">No SIMILAR_TO edges above current threshold.</div>'
        st.markdown(
            f'<div class="pg-surface"><div class="pg-surface-title">SIMILAR_TO ({len(similar_papers)})</div>'
            f'{sim_rows}</div>',
            unsafe_allow_html=True,
        )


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
            f'<div style="display:flex; gap:0.5rem; justify-content:flex-end; padding-top:1.45rem; flex-wrap:wrap;">'
            f'<span class="pg-badge pg-badge-amber">{kg.paper_count} papers</span>'
            f'<span class="pg-badge pg-badge-teal">{kw_nodes} keywords</span>'
            f'<span class="pg-badge pg-badge-muted">{kg.similarity_edge_count} SIMILAR_TO</span>'
            f'<span class="pg-badge pg-badge-muted">{kw_edges} HAS_KEYWORD</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    graph_html = build_pyvis_html(kg, show_keywords=show_keywords, height="640px")
    components.html(graph_html, height=655, scrolling=False)

    st.markdown(
        '<div class="pg-legend-bar">'
        '<span><span class="pg-dot" style="background:#E5A93C;"></span>Paper node &amp; SIMILAR_TO edge</span>'
        '<span><span class="pg-dot" style="background:#2DD4BF;"></span>Keyword node &amp; PAPER_HAS_KEYWORD edge</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Node Inspector")
    _render_paper_inspector(kg.graph)
