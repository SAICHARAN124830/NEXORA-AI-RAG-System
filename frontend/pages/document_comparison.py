"""Compare two indexed PDFs using balanced, source-scoped RAG evidence."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import get_settings
from frontend.components import (
    render_empty_state,
    render_hero_banner,
    render_source_evidence,
)
from frontend.state import get_model_preferences, get_rag_pipeline, load_workspace_snapshot


def render_page() -> None:
    """Render a grounded side-by-side comparison of two indexed documents."""
    settings = get_settings()
    preferences = get_model_preferences(settings)
    snapshot = load_workspace_snapshot(settings)
    indexed_docs = [doc for doc in snapshot.documents if doc.get("status") == "indexed"]

    render_hero_banner(
        badge="Cross-Document Analysis",
        title="Document Comparison",
        subtitle=(
            "Compare similarities and differences using separately retrieved evidence from both PDFs, "
            "with source excerpts and page-level provenance."
        ),
        icon="compare",
    )

    if len(indexed_docs) < 2:
        render_empty_state(
            title="At Least Two Indexed Documents Required",
            description=(
                f"Currently indexed documents: {len(indexed_docs)}. Upload and process at least two "
                "searchable PDFs in Document Library before running a comparison."
            ),
            icon="compare",
            badge="Awaiting 2+ Indexed PDFs",
        )
        return

    doc_labels = {
        f"{doc['filename']} · {str(doc['doc_id'])[:8]}": str(doc["doc_id"]) for doc in indexed_docs
    }
    doc_by_id = {str(doc["doc_id"]): doc for doc in indexed_docs}
    source_paths = {
        str(doc["doc_id"]): str(doc["file_path"]) for doc in indexed_docs if doc.get("file_path")
    }
    labels = list(doc_labels)
    col_a, col_b, col_focus, col_depth = st.columns([1.2, 1.2, 1.5, 0.8], gap="medium")
    with col_a:
        label_a = st.selectbox("Document A", labels, key="compare_doc_a")
    with col_b:
        label_b = st.selectbox(
            "Document B",
            labels,
            index=1,
            key="compare_doc_b",
        )
    with col_focus:
        focus = st.text_input(
            "Comparison Focus (optional)",
            placeholder="e.g., architecture, service levels, key findings",
            key="compare_focus",
        )
    with col_depth:
        top_k = st.slider(
            "Evidence per PDF",
            min_value=1,
            max_value=5,
            value=3,
            key="compare_top_k",
        )

    selected_a = doc_labels[label_a]
    selected_b = doc_labels[label_b]
    if selected_a == selected_b:
        st.info("Select two different PDFs to enable a comparison.")

    if st.button(
        "Compare Selected Documents",
        type="primary",
        width="stretch",
        disabled=selected_a == selected_b,
    ):
        st.session_state.pop("nx_document_comparison", None)
        try:
            with st.spinner("Retrieving evidence from both PDFs and generating a comparison..."):
                result = get_rag_pipeline(settings, preferences).compare_documents(
                    selected_a,
                    selected_b,
                    focus=focus,
                    top_k_per_document=top_k,
                )
        except Exception as exc:
            st.error(f"Document comparison failed: {exc}")
        else:
            st.session_state["nx_document_comparison"] = {
                "doc_ids": [selected_a, selected_b],
                "focus": focus,
                "result": result.model_dump(),
            }
            st.rerun()

    saved: dict[str, Any] | None = st.session_state.get("nx_document_comparison")
    if not saved:
        return
    if saved["doc_ids"] != [selected_a, selected_b] or saved["focus"] != focus:
        st.session_state.pop("nx_document_comparison", None)
        return

    result = saved["result"]
    st.markdown("### Comparison Findings")
    if not result["evidence_found"]:
        st.warning(
            "Insufficient evidence was retrieved from both documents to make a balanced comparison."
        )
        return

    st.markdown(result["answer"])
    st.caption(
        f"{result['model_name']} · {result['latency_ms']:.0f} ms · "
        f"{len(result['citations'])} supporting evidence excerpt(s)"
    )
    evidence_by_doc: dict[str, list[dict[str, Any]]] = {
        selected_a: [],
        selected_b: [],
    }
    for citation in result["citations"]:
        evidence_by_doc.setdefault(str(citation["doc_id"]), []).append(citation)

    col_evidence_a, col_evidence_b = st.columns(2, gap="large")
    for column, doc_id in ((col_evidence_a, selected_a), (col_evidence_b, selected_b)):
        with column:
            doc = doc_by_id[doc_id]
            st.markdown(f"#### {doc['filename']}")
            citations = evidence_by_doc.get(doc_id, [])
            if not citations:
                st.warning("No supporting excerpt was returned for this document.")
            for citation_index, citation in enumerate(citations):
                render_source_evidence(
                    citation,
                    source_path=source_paths.get(doc_id),
                    key=f"compare_{doc_id}_{citation_index}",
                )
