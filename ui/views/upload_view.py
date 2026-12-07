"""Upload Papers page: multi-PDF upload, duplicate/scanned handling, and rerun safety."""

import streamlit as st

from core import pipeline
from core.embedder import Embedder
from core.pdf_extractor import PDFExtractionError


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def render_upload(embedder: Embedder) -> None:
    """Render the Upload Papers page."""
    st.title("Upload Papers")
    st.caption("Upload one or more research PDFs to extract, chunk, embed, and index them locally.")

    if "processed_file_keys" not in st.session_state:
        st.session_state["processed_file_keys"] = set()
    if "last_upload_results" not in st.session_state:
        st.session_state["last_upload_results"] = []

    uploaded_files = st.file_uploader(
        "Select PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.markdown("#### Selected Files")
        pending_files = []
        for f in uploaded_files:
            file_key = (f.name, f.size)
            already_done = file_key in st.session_state["processed_file_keys"]
            status_tag = "Already processed in this session" if already_done else "Ready"
            st.write(f"- **{f.name}** (`{_format_size(f.size)}`) — {status_tag}")
            if not already_done:
                pending_files.append(f)

        if pending_files and st.button("Process Uploaded PDFs", type="primary"):
            results_log = []
            progress = st.progress(0.0, text="Starting PDF ingestion...")
            total = len(pending_files)

            for idx, uploaded in enumerate(pending_files):
                progress.progress((idx) / total, text=f"Processing {uploaded.name}...")
                try:
                    pdf_bytes = uploaded.getvalue()
                    res = pipeline.ingest_pdf_bytes(
                        pdf_bytes=pdf_bytes,
                        filename=uploaded.name,
                        embedder=embedder,
                    )
                    results_log.append((uploaded.name, res.status, res.message))
                    st.session_state["processed_file_keys"].add((uploaded.name, uploaded.size))
                except PDFExtractionError as exc:
                    results_log.append((uploaded.name, "error", f"PDF extraction error: {exc}"))
                except Exception as exc:
                    results_log.append((uploaded.name, "error", f"Ingestion failed: {exc}"))

            progress.progress(1.0, text="Processing complete.")
            st.session_state["last_upload_results"] = results_log
            st.rerun()

    if st.session_state["last_upload_results"]:
        st.markdown("#### Ingestion Results")
        for fname, status, msg in st.session_state["last_upload_results"]:
            if status == "ingested":
                st.success(f"**{fname}:** {msg}")
            elif status == "duplicate":
                st.info(f"**{fname}:** {msg}")
            elif status == "scanned_warning":
                st.warning(f"**{fname}:** {msg}")
            else:
                st.error(f"**{fname}:** {msg}")
