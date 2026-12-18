"""Page 2: Document Library — PDF upload zone, real status listing, and deletion controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import get_settings
from frontend.components import (
    render_document_card,
    render_empty_state,
    render_hero_banner,
    render_info_card,
    render_kpi_grid,
)
from frontend.state import get_document_ingestion_service, load_workspace_snapshot


def render_page() -> None:
    """Render the Document Library page."""
    settings = get_settings()
    snapshot = load_workspace_snapshot(settings)

    render_hero_banner(
        badge="Corpus & Ingestion Management",
        title="Document Library",
        subtitle=(
            "Upload PDF documents, monitor real page-extraction and chunk-indexing status, "
            "and manage stored documents across SQLite and ChromaDB."
        ),
        icon="documents",
    )

    pending_or_failed = sum(
        1
        for d in snapshot.documents
        if str(d.get("status", "")).lower() in {"pending", "processing", "failed"}
    )

    render_kpi_grid(
        [
            {
                "label": "Total Documents",
                "value": str(snapshot.total_documents),
                "icon": "documents",
                "color": "#8B5CF6",
            },
            {
                "label": "Indexed Documents",
                "value": str(snapshot.indexed_documents),
                "icon": "check",
                "color": "#10B981",
            },
            {
                "label": "Pending / Failed",
                "value": str(pending_or_failed),
                "icon": "alert",
                "color": "#F59E0B",
            },
            {
                "label": "Indexed Chunks",
                "value": f"{snapshot.total_chunks:,}",
                "icon": "layers",
                "color": "#38BDF8",
            },
        ]
    )

    col_upload, col_spec = st.columns([1.8, 1.0], gap="large")

    with col_upload:
        st.markdown("### Upload PDF Documents")
        uploaded_files = st.file_uploader(
            "Drag and drop PDF files here",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDFs. Identical file contents are indexed only once.",
        )

        if uploaded_files:
            staged_rows = [
                {
                    "Filename": f.name,
                    "Size (KB)": round(len(f.getvalue()) / 1024, 1),
                    "Stage Status": "Selected locally · Not stored",
                }
                for f in uploaded_files
            ]
            st.dataframe(pd.DataFrame(staged_rows), width="stretch", hide_index=True)

        if st.button(
            "Process & Index Uploaded PDFs",
            width="stretch",
            disabled=not uploaded_files,
            help="Extract text, split pages into chunks, embed, and store in SQLite and ChromaDB.",
        ):
            try:
                service = get_document_ingestion_service(settings)
                results = service.ingest_documents(
                    [(file.name, file.getvalue()) for file in uploaded_files]
                )
            except Exception as exc:
                st.error(f"Document ingestion failed: {exc}")
            else:
                st.session_state["nx_ingestion_results"] = [
                    {
                        "filename": result.filename,
                        "status": result.status,
                        "duplicate": result.duplicate,
                        "chunk_count": result.chunk_count,
                        "error_message": result.error_message,
                    }
                    for result in results
                ]
                st.rerun()

        for result in st.session_state.pop("nx_ingestion_results", []):
            if result["status"] == "failed":
                st.error(f"{result['filename']}: {result['error_message']}")
            elif result["duplicate"]:
                st.info(
                    f"{result['filename']}: already indexed or being ingested; "
                    "no duplicate was created."
                )
            else:
                st.success(f"{result['filename']}: indexed {result['chunk_count']} chunk(s).")

    with col_spec:
        render_info_card(
            title="Ingestion Pipeline Spec",
            body_html=(
                f"<div><strong>Documents Folder:</strong> <code>{settings.documents_dir}/</code></div>"
                f"<div><strong>Chunk Window:</strong> <code>{settings.chunk_min_tokens}–{settings.chunk_max_tokens}</code> tokens</div>"
                f"<div><strong>Overlap:</strong> <code>{settings.chunk_overlap_tokens}</code> tokens</div>"
                f"<div><strong>Embeddings:</strong> <code>{settings.embedding_model}</code></div>"
                f"<div><strong>Vector Collection:</strong> <code>{settings.chroma_collection_name}</code></div>"
            ),
            icon="upload",
            pill_text="INGESTION READY",
            pill_variant="ok",
        )

    st.markdown("---")
    st.markdown("### Document Listing & Processing Status")

    if not snapshot.documents:
        render_empty_state(
            title="No Documents Indexed in Library",
            description=(
                "This table displays real documents persisted in SQLite along with their exact page counts, "
                "chunk counts, token totals, and processing statuses. Upload and index PDFs here to populate it."
            ),
            icon="documents",
            badge="Empty Document Store",
        )
        return

    for doc in snapshot.documents:
        render_document_card(doc)
        if doc.get("error_message"):
            st.warning(f"{doc['filename']}: {doc['error_message']}")

    st.markdown("### Delete Document")
    doc_options = {
        f"{d['filename']} ({d['status']} · {d.get('chunk_count', 0)} chunks)": d["doc_id"]
        for d in snapshot.documents
    }
    selected_label = st.selectbox("Select document to remove", list(doc_options.keys()))
    if st.button(
        "Delete Selected Document",
        type="secondary",
        disabled=False,
        key=f"delete_{doc_options[selected_label]}",
        help="Remove this document from SQLite, ChromaDB, and local PDF storage.",
    ):
        try:
            deleted = get_document_ingestion_service(settings).delete_document(
                doc_options[selected_label]
            )
        except Exception as exc:
            st.error(f"Document deletion failed: {exc}")
        else:
            if deleted:
                st.success("Document and its indexed chunks were deleted.")
                st.rerun()
            else:
                st.error("The selected document no longer exists.")
