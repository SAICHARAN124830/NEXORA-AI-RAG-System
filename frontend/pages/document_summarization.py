"""Grounded summaries of indexed PDFs."""

from __future__ import annotations

import streamlit as st

from config import get_settings
from frontend.components import render_empty_state, render_hero_banner
from frontend.state import (
    get_document_summarizer,
    get_model_preferences,
    load_workspace_snapshot,
)


def render_page() -> None:
    """Render a document picker and generate summaries from stored source chunks."""
    settings = get_settings()
    preferences = get_model_preferences(settings)
    snapshot = load_workspace_snapshot(settings)
    documents = [doc for doc in snapshot.documents if doc.get("status") == "indexed"]

    render_hero_banner(
        badge="Grounded Document Intelligence",
        title="Document Summarization",
        subtitle=(
            "Generate a concise, evidence-grounded summary from the selected PDF's indexed text, "
            "with source-page coverage and transparent model latency."
        ),
        icon="documents",
    )

    if not documents:
        render_empty_state(
            title="No Indexed Documents to Summarize",
            description="Upload and index a searchable PDF in Document Library before generating a summary.",
            icon="documents",
            badge="Awaiting Indexed PDFs",
        )
        return

    doc_options = {
        f"{doc['filename']} · {str(doc['doc_id'])[:8]}": str(doc["doc_id"]) for doc in documents
    }
    selected_label = st.selectbox("Document", list(doc_options))
    selected_doc_id = doc_options[selected_label]
    saved = st.session_state.get("nx_document_summary")
    if saved and saved["doc_id"] != selected_doc_id:
        st.session_state.pop("nx_document_summary", None)
        saved = None

    if st.button(
        "Generate Document Summary",
        type="primary",
        width="stretch",
        key="generate_document_summary",
    ):
        st.session_state.pop("nx_document_summary", None)
        try:
            with st.spinner("Reading indexed evidence and generating a document summary..."):
                result = get_document_summarizer(settings, preferences).summarize(selected_doc_id)
        except Exception as exc:
            st.error(f"Document summarization failed: {exc}")
        else:
            st.session_state["nx_document_summary"] = result.model_dump()
            st.rerun()

    if saved:
        st.markdown("### Executive Summary")
        st.markdown(saved["summary"], unsafe_allow_html=False)
        st.caption(
            f"{saved['filename']} · {saved['chunk_count']} indexed chunks · "
            f"{len(saved['source_pages'])} source pages · {saved['model_name']} · "
            f"{saved['latency_ms']:.0f} ms"
        )
        if saved["source_pages"]:
            st.caption(
                "Indexed source pages: " + ", ".join(str(page) for page in saved["source_pages"])
            )
