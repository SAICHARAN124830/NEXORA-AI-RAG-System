"""Page 1: Overview Dashboard — Workspace telemetry, recent documents, and quick navigation."""

from __future__ import annotations

import streamlit as st

from config import get_settings
from frontend.components import (
    render_document_card,
    render_empty_state,
    render_hero_banner,
    render_info_card,
    render_kpi_grid,
    render_status_pill,
)
from frontend.state import get_cached_ollama_probe, get_model_preferences, load_workspace_snapshot


def render_page() -> None:
    """Render the NEXORA AI Overview Dashboard."""
    settings = get_settings()
    prefs = get_model_preferences(settings)
    snapshot = load_workspace_snapshot(settings)
    ollama_probe = get_cached_ollama_probe(prefs["ollama_base_url"], prefs["ollama_model"])

    render_hero_banner(
        badge="NEXORA AI · Workspace Overview",
        title="Welcome to NEXORA AI",
        subtitle=(
            "Intelligent Document Research Assistant engineered for grounded PDF analysis, "
            "hybrid semantic + BM25 retrieval, cross-encoder reranking, and verifiable page citations."
        ),
        icon="sparkles",
    )

    llm_sub = (
        "Connected & Ready"
        if (ollama_probe.reachable and ollama_probe.model_available)
        else ("Server Online · Pull Model" if ollama_probe.reachable else "Local Daemon Offline")
    )

    render_kpi_grid(
        [
            {
                "label": "Total Uploaded Documents",
                "value": str(snapshot.total_documents),
                "sub": f"{snapshot.indexed_documents} indexed",
                "icon": "documents",
                "color": "#8B5CF6",
            },
            {
                "label": "Total Indexed Chunks",
                "value": f"{snapshot.total_chunks:,}",
                "sub": f"{snapshot.total_pages:,} source pages",
                "icon": "layers",
                "color": "#38BDF8",
            },
            {
                "label": "RAG Queries Executed",
                "value": f"{snapshot.total_rag_queries:,}",
                "sub": (
                    f"{snapshot.grounded_queries} grounded"
                    if snapshot.total_rag_queries > 0
                    else "Awaiting first query"
                ),
                "icon": "chat",
                "color": "#10B981",
            },
            {
                "label": "Active LLM Engine",
                "value": prefs["ollama_model"],
                "sub": llm_sub,
                "icon": "cpu",
                "color": "#A78BFA",
            },
        ]
    )

    col_recent, col_actions = st.columns([1.45, 1.0], gap="large")

    with col_recent:
        st.markdown("### Recent Documents")
        if snapshot.documents:
            for doc in snapshot.documents[:5]:
                render_document_card(doc)
        else:
            render_empty_state(
                title="No Documents Uploaded Yet",
                description=(
                    "Your workspace is ready. Once PDFs are uploaded and indexed in Document Library, "
                    "recent files with real page counts, chunk totals, and status badges will appear here."
                ),
                icon="documents",
                badge="Empty Corpus",
            )

    with col_actions:
        st.markdown("### Quick Actions")
        pages = st.session_state.get("_nx_pages", {})

        a1, a2 = st.columns(2)
        with a1:
            if st.button("Open Document Library", width="stretch", disabled="library" not in pages):
                st.switch_page(pages["library"])
            if st.button(
                "Compare Documents",
                width="stretch",
                type="secondary",
                disabled="compare" not in pages,
            ):
                st.switch_page(pages["compare"])
        with a2:
            if st.button("Open Knowledge Chat", width="stretch", disabled="chat" not in pages):
                st.switch_page(pages["chat"])
            if st.button(
                "Open Evaluation Lab",
                width="stretch",
                type="secondary",
                disabled="eval" not in pages,
            ):
                st.switch_page(pages["eval"])

        if st.button(
            "Workspace Analytics & Settings",
            width="stretch",
            type="secondary",
            disabled="analytics" not in pages,
        ):
            st.switch_page(pages["analytics"])

        readiness = snapshot.readiness
        if readiness is not None:
            rows = [
                ("SQLite & Schema", readiness.database_ready),
                ("PDF Extract & Chunking", readiness.ingestion_ready),
                ("Embeddings & ChromaDB", readiness.embeddings_ready),
                ("Hybrid RRF & Reranker", readiness.retrieval_ready),
                ("Ollama Grounded LLM", readiness.generation_ready),
                ("Evaluation Engine", readiness.evaluation_ready),
            ]
            status_lines = "".join(
                f"<div style='display:flex;justify-content:space-between;align-items:center;padding:4px 0;'>"
                f"<span>{name}</span>"
                f"{render_status_pill('READY' if ok else 'PENDING', 'ok' if ok else 'info')}"
                f"</div>"
                for name, ok in rows
            )
            render_info_card(
                title="System Pipeline Readiness",
                body_html=status_lines,
                icon="shield",
                pill_text="LIVE CHECK",
                pill_variant="purple",
            )
