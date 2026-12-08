"""Upload view: drag-and-drop PDF queue, atomic ingestion, and outcome feed."""

import html

import streamlit as st

from core import pipeline
from core.embedder import Embedder
from core.pdf_extractor import PDFExtractionError
from ui.theme import render_empty_state, render_page_header


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def render_upload(embedder: Embedder, stats: dict[str, int] | None = None) -> None:
    """Render the Upload workspace."""
    render_page_header(
        section="Ingestion",
        title="Upload Research Papers",
        subtitle="Drop PDFs below to extract page-tracked chunks, compute embeddings, and update your knowledge graph.",
        stats=stats,
    )

    if "processed_file_keys" not in st.session_state:
        st.session_state["processed_file_keys"] = set()
    if "last_upload_results" not in st.session_state:
        st.session_state["last_upload_results"] = []

    uploaded_files = st.file_uploader(
        "Drag and drop PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        queue_rows = []
        pending_files = []
        for f in uploaded_files:
            file_key = (f.name, f.size)
            done = file_key in st.session_state["processed_file_keys"]
            badge = (
                '<span class="pg-badge pg-badge-muted">Processed</span>'
                if done
                else '<span class="pg-badge pg-badge-amber">Queued</span>'
            )
            queue_rows.append(
                f"""
                <div class="pg-list-row">
                    <div>
                        <div class="pg-list-title">{html.escape(f.name)}</div>
                        <div class="pg-list-meta">{_format_size(f.size)}</div>
                    </div>
                    {badge}
                </div>
                """
            )
            if not done:
                pending_files.append(f)

        st.markdown(
            f'<div class="pg-surface"><div class="pg-surface-title">Selected Documents</div>{"".join(queue_rows)}</div>',
            unsafe_allow_html=True,
        )

        if pending_files and st.button("Ingest Selected Documents", type="primary"):
            results_log = []
            progress = st.progress(0.0, text="Preparing ingestion...")
            total = len(pending_files)

            for idx, uploaded in enumerate(pending_files):
                progress.progress(idx / total, text=f"Processing {uploaded.name}...")
                try:
                    res = pipeline.ingest_pdf_bytes(
                        pdf_bytes=uploaded.getvalue(),
                        filename=uploaded.name,
                        embedder=embedder,
                    )
                    results_log.append((uploaded.name, res.status, res.message))
                    st.session_state["processed_file_keys"].add((uploaded.name, uploaded.size))
                except PDFExtractionError as exc:
                    results_log.append((uploaded.name, "error", f"PDF extraction error: {exc}"))
                except Exception as exc:
                    results_log.append((uploaded.name, "error", f"Ingestion failed: {exc}"))

            progress.progress(1.0, text="Ingestion complete.")
            st.session_state["last_upload_results"] = results_log
            st.rerun()
    elif not st.session_state["last_upload_results"]:
        render_empty_state(
            "No files selected",
            "Supported format: text-based PDFs. Duplicate files are detected automatically via SHA-256.",
        )

    if st.session_state["last_upload_results"]:
        st.markdown("#### Ingestion Outcomes")
        for fname, status, msg in st.session_state["last_upload_results"]:
            if status == "ingested":
                st.success(f"**{fname}** — {msg}")
            elif status == "duplicate":
                st.info(f"**{fname}** — {msg}")
            elif status == "scanned_warning":
                st.warning(f"**{fname}** — {msg}")
            else:
                st.error(f"**{fname}** — {msg}")
