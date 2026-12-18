"""Grounded document Q&A with conversation history and source evidence."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from config import get_settings
from frontend.components import (
    render_empty_state,
    render_hero_banner,
    render_source_evidence,
)
from frontend.state import get_model_preferences, get_rag_pipeline, load_workspace_snapshot


def _render_turn_sources(
    turn: dict[str, Any],
    *,
    source_paths: dict[str, str],
    turn_index: int,
) -> None:
    citations = turn.get("citations", [])
    if citations:
        st.caption("Supporting sources")
        for citation_index, citation in enumerate(citations):
            render_source_evidence(
                citation,
                source_path=source_paths.get(str(citation["doc_id"])),
                key=f"history_{turn_index}_{citation_index}",
            )
    elif turn.get("evidence_found") is False:
        st.warning("No supporting evidence was found in the indexed documents.")

    retrieval_debug = turn.get("retrieval_debug")
    if retrieval_debug:
        with st.expander("Retrieval Debug (temporary)"):
            st.caption(f"Query: {retrieval_debug['query']}")
            selected_ids = retrieval_debug.get("selected_document_ids")
            st.caption(
                "Selected document IDs: "
                + (", ".join(selected_ids) if selected_ids else "All indexed documents")
            )
            metric_columns = st.columns(4)
            metric_columns[0].metric(
                "Chroma results",
                retrieval_debug["dense_result_count"],
            )
            metric_columns[1].metric(
                "BM25 results",
                retrieval_debug["bm25_result_count"],
            )
            metric_columns[2].metric(
                "Hybrid results",
                retrieval_debug["hybrid_result_count"],
            )
            metric_columns[3].metric(
                "Reranked",
                retrieval_debug["reranked_result_count"],
            )
            st.caption(
                f"Evidence validation: "
                f"{retrieval_debug['evidence_validation_passed_count']} passed "
                f"(threshold {retrieval_debug['evidence_threshold']:.2f}); "
                f"{'evidence accepted' if retrieval_debug['evidence_validation_result'] else 'no evidence accepted'}."
            )
            for result_index, result in enumerate(retrieval_debug["results"], start=1):
                page_start = result["page_start"]
                page_end = result["page_end"]
                page_label = (
                    f"p. {page_start}" if page_start == page_end else f"pp. {page_start}-{page_end}"
                )
                st.markdown(f"**{result_index}. {result['filename']} · {page_label}**")
                st.caption(
                    f"Dense similarity {result['dense_score']!s} · "
                    f"BM25 {result['bm25_score']!s} · "
                    f"RRF {result['rrf_score']:.6f} · "
                    f"Rerank {result['rerank_score']:.3f} · "
                    f"{'passed' if result['passes_evidence_validation'] else 'rejected'}"
                )
                st.text(result["text"])


def render_page() -> None:
    """Render the conversational RAG workspace."""
    settings = get_settings()
    preferences = get_model_preferences(settings)
    snapshot = load_workspace_snapshot(settings)
    indexed_docs = [doc for doc in snapshot.documents if doc.get("status") == "indexed"]
    readiness = snapshot.readiness
    chat_ready = bool(
        indexed_docs
        and readiness
        and readiness.database_ready
        and readiness.ingestion_ready
        and readiness.embeddings_ready
        and readiness.retrieval_ready
        and readiness.generation_ready
    )

    render_hero_banner(
        badge="Grounded Multi-Document Q&A",
        title="AI Knowledge Chat",
        subtitle=(
            "Ask questions about indexed PDFs. Answers are generated from retrieved evidence "
            "and include source pages, excerpts, and access to the original document."
        ),
        icon="chat",
    )

    if "nx_chat_history" not in st.session_state:
        st.session_state["nx_chat_history"] = []
    if "nx_chat_session_id" not in st.session_state:
        st.session_state["nx_chat_session_id"] = str(uuid.uuid4())

    chat_error = st.session_state.pop("nx_chat_error", None)
    if chat_error:
        st.error(f"Unable to answer the previous question: {chat_error}")

    doc_labels = {
        f"{doc['filename']} · {str(doc['doc_id'])[:8]}": str(doc["doc_id"]) for doc in indexed_docs
    }
    source_paths = {
        str(doc["doc_id"]): str(doc["file_path"]) for doc in indexed_docs if doc.get("file_path")
    }

    scope_col, strategy_col, topk_col, clear_col = st.columns([2.2, 1.1, 0.9, 0.8])
    with scope_col:
        selected_doc_labels = st.multiselect(
            "Document Scope",
            options=list(doc_labels),
            default=[],
            placeholder="All indexed documents" if doc_labels else "No indexed documents available",
            disabled=not chat_ready,
            help="Leave empty to search all indexed documents.",
        )
    with strategy_col:
        st.selectbox(
            "Retrieval Strategy",
            options=["Hybrid (Semantic + BM25 RRF)"],
            disabled=True,
        )
    with topk_col:
        top_k = st.slider(
            "Top-K Chunks",
            min_value=2,
            max_value=10,
            value=max(2, min(10, int(preferences["top_k"]))),
            disabled=not chat_ready,
        )
    with clear_col:
        has_history = bool(st.session_state["nx_chat_history"])
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "Clear Chat",
            width="stretch",
            type="secondary",
            disabled=not has_history,
        ):
            st.session_state["nx_chat_history"] = []
            st.session_state.pop("nx_pending_question", None)
            st.rerun()

    chat_col, context_col = st.columns([1.65, 1.0], gap="large")
    history: list[dict[str, Any]] = st.session_state["nx_chat_history"]

    with chat_col:
        st.markdown("### Conversation")
        if history:
            for turn_index, turn in enumerate(history):
                with st.chat_message(turn["role"]):
                    st.markdown(turn["content"])
                    if turn["role"] == "assistant":
                        _render_turn_sources(
                            turn,
                            source_paths=source_paths,
                            turn_index=turn_index,
                        )
                        for followup_index, question in enumerate(
                            turn.get("followup_questions", [])
                        ):
                            if st.button(
                                question,
                                key=f"followup_{turn_index}_{followup_index}",
                                width="stretch",
                                type="secondary",
                                disabled=not chat_ready,
                            ):
                                st.session_state["nx_pending_question"] = question
        else:
            render_empty_state(
                title="Start a Document Conversation",
                description=(
                    "Ask about your indexed PDFs. Each answer is generated by the RAG backend "
                    "and includes its retrieved source excerpts, or a clear insufficient-evidence message."
                ),
                icon="chat",
                badge="Ready to Chat" if chat_ready else "Index a PDF to Begin",
            )

        prompt = st.chat_input(
            "Ask a question about your indexed PDFs...",
            disabled=not chat_ready,
        )
        pending_prompt = st.session_state.pop("nx_pending_question", None)
        if not prompt:
            prompt = pending_prompt

        if prompt:
            history.append({"role": "user", "content": prompt})
            st.session_state["nx_chat_history"] = history
            try:
                with st.spinner("Retrieving evidence and generating an answer..."):
                    result = get_rag_pipeline(settings, preferences).answer(
                        prompt,
                        doc_ids=[doc_labels[label] for label in selected_doc_labels] or None,
                        top_k=top_k,
                        session_id=st.session_state["nx_chat_session_id"],
                        include_retrieval_debug=True,
                    )
            except Exception as exc:
                st.session_state["nx_chat_error"] = str(exc)
                st.rerun()
            else:
                history.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "evidence_found": result.evidence_found,
                        "citations": [citation.model_dump() for citation in result.citations],
                        "followup_questions": result.followup_questions,
                        "model_name": result.model_name,
                        "latency_ms": result.latency_ms,
                        "retrieval_debug": result.retrieval_debug,
                    }
                )
                st.session_state["nx_chat_history"] = history
                st.rerun()

    with context_col:
        st.markdown("### Latest Answer Sources")
        latest_answer = next(
            (turn for turn in reversed(history) if turn["role"] == "assistant"),
            None,
        )
        if latest_answer is None:
            render_empty_state(
                title="No Sources Yet",
                description=(
                    "Verified document names, page numbers, evidence excerpts, and original PDF access "
                    "will appear here after an answer."
                ),
                icon="shield",
                badge="Source Inspector",
            )
        elif not latest_answer.get("evidence_found"):
            st.warning("No supporting evidence was found in the indexed documents.")
        else:
            st.caption(
                f"{latest_answer.get('model_name', preferences['ollama_model'])} · "
                f"{latest_answer.get('latency_ms', 0):.0f} ms"
            )
            for citation_index, citation in enumerate(latest_answer.get("citations", [])):
                render_source_evidence(
                    citation,
                    source_path=source_paths.get(str(citation["doc_id"])),
                    key=f"latest_{citation_index}",
                )
