"""Grounded RAG evaluation and persisted retrieval scorecards."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.evaluation.evaluator import (
    DEFAULT_STRATEGIES,
    EvalCase,
    EvaluationReport,
    RAGEvaluator,
)
from config import get_settings
from frontend.components import (
    plotly_dark_layout,
    render_empty_state,
    render_hero_banner,
    render_source_evidence,
)
from frontend.state import get_model_preferences, get_rag_pipeline, load_workspace_snapshot

BENCHMARK_TEMPLATE = json.dumps(
    [
        {
            "question": "What does the source document say about [topic]?",
            "expected_filename": "source.pdf",
            "expected_page": 1,
            "expected_keywords": ["topic"],
        }
    ],
    indent=2,
)


def _parse_eval_file(filename: str, raw_bytes: bytes) -> list[EvalCase]:
    """Parse and validate real benchmark ground truth from JSON or CSV."""
    if filename.lower().endswith(".json"):
        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON benchmark must contain a list of case objects.")
        cases = [EvalCase.model_validate(item) for item in payload]
    elif filename.lower().endswith(".csv"):
        df = pd.read_csv(pd.io.common.BytesIO(raw_bytes))
        if "question" not in df.columns:
            raise ValueError("CSV benchmark must include a 'question' column.")
        cases = []
        for _, row in df.iterrows():
            keywords_raw = row.get("expected_keywords", "")
            keywords = (
                [word.strip() for word in str(keywords_raw).split(",") if word.strip()]
                if pd.notna(keywords_raw)
                else []
            )
            page = row.get("expected_page")
            cases.append(
                EvalCase(
                    question=str(row["question"]),
                    expected_doc_id=_optional_csv_string(row.get("expected_doc_id")),
                    expected_filename=_optional_csv_string(row.get("expected_filename")),
                    expected_page=int(page) if pd.notna(page) else None,
                    reference_answer=_optional_csv_string(row.get("reference_answer")),
                    expected_keywords=keywords,
                )
            )
    else:
        raise ValueError("Benchmark files must use a .json or .csv extension.")
    if not cases:
        raise ValueError("Benchmark file contains no evaluation cases.")
    return cases


def _optional_csv_string(value: Any) -> str | None:
    return str(value).strip() if pd.notna(value) and str(value).strip() else None


def _persist_report(report: EvaluationReport, database: Any) -> None:
    database.save_evaluation_run(
        run_id=report.run_id,
        dataset_name=report.dataset_name,
        strategies=report.strategies,
        top_k=report.top_k,
        summary_metrics={
            metric.strategy: metric.model_dump(exclude={"strategy"})
            for metric in report.summary_metrics
        },
        case_results=[result.model_dump() for result in report.case_results],
    )


def _render_rag_vs_llm(
    *,
    settings: Any,
    preferences: dict[str, Any],
    has_indexed_documents: bool,
    source_paths: dict[str, str],
) -> None:
    st.markdown("### Side-by-Side Grounding Arena")
    if not has_indexed_documents:
        st.info("Index at least one PDF to run a grounded RAG comparison.")

    with st.form("rag_vs_llm_form"):
        question = st.text_input(
            "Test Prompt",
            placeholder="Ask a factual question about your indexed PDFs...",
        )
        submitted = st.form_submit_button(
            "Run RAG vs Normal LLM Comparison",
            type="primary",
            width="stretch",
            disabled=not has_indexed_documents,
        )

    if submitted:
        if not question.strip():
            st.error("Enter a question before running the comparison.")
        else:
            st.session_state.pop("nx_model_comparison", None)
            pipeline = get_rag_pipeline(settings, preferences)
            try:
                with st.spinner("Running the grounded RAG response..."):
                    rag_result = pipeline.answer(question.strip())
            except Exception as exc:
                st.error(f"RAG response failed: {exc}")
            else:
                try:
                    with st.spinner("Running the normal LLM response without retrieval..."):
                        normal_result = pipeline.generator.generate_ungrounded_answer(
                            question.strip()
                        )
                except Exception as exc:
                    st.error(f"Normal LLM response failed: {exc}")
                else:
                    run_id = str(uuid4())
                    try:
                        pipeline.database.save_evaluation_run(
                            run_id=run_id,
                            dataset_name=f"RAG vs Normal LLM: {question.strip()[:80]}",
                            strategies=["rag", "normal_llm"],
                            top_k=int(preferences["top_k"]),
                            summary_metrics={
                                "rag": {
                                    "latency_ms": rag_result.latency_ms,
                                    "evidence_found": rag_result.evidence_found,
                                    "citation_count": len(rag_result.citations),
                                    "model_name": rag_result.model_name,
                                },
                                "normal_llm": {
                                    "latency_ms": normal_result.latency_ms,
                                    "evidence_found": False,
                                    "citation_count": 0,
                                    "model_name": normal_result.model_name,
                                },
                            },
                            case_results=[
                                {
                                    "question": question.strip(),
                                    "strategy": strategy,
                                    "answer": answer.answer,
                                    "latency_ms": answer.latency_ms,
                                    "evidence_found": answer.evidence_found,
                                    "citation_count": len(answer.citations),
                                    "model_name": answer.model_name,
                                }
                                for strategy, answer in (
                                    ("rag", rag_result),
                                    ("normal_llm", normal_result),
                                )
                            ],
                        )
                    except Exception as exc:
                        st.error(f"Could not persist the comparison results: {exc}")
                    else:
                        st.session_state["nx_model_comparison"] = {
                            "run_id": run_id,
                            "question": question.strip(),
                            "rag": rag_result.model_dump(),
                            "normal_llm": normal_result.model_dump(),
                        }
                        st.rerun()

    comparison = st.session_state.get("nx_model_comparison")
    if comparison and comparison["question"] != question.strip():
        st.session_state.pop("nx_model_comparison", None)
        comparison = None
    if comparison:
        st.caption(
            f"Saved evaluation run {comparison['run_id']} · Question: {comparison['question']}"
        )
        col_normal, col_rag = st.columns(2, gap="large")
        with col_normal:
            st.markdown("#### Normal LLM · No Retrieved Context")
            st.markdown(comparison["normal_llm"]["answer"])
            st.caption(
                f"{comparison['normal_llm']['model_name']} · "
                f"{comparison['normal_llm']['latency_ms']:.0f} ms · no citations"
            )
        with col_rag:
            st.markdown("#### NEXORA RAG · Retrieved Evidence")
            st.markdown(comparison["rag"]["answer"])
            rag = comparison["rag"]
            st.caption(
                f"{rag['model_name']} · {rag['latency_ms']:.0f} ms · "
                f"{'evidence found' if rag['evidence_found'] else 'insufficient evidence'}"
            )
            for index, citation in enumerate(rag["citations"]):
                render_source_evidence(
                    citation,
                    source_path=source_paths.get(str(citation["doc_id"])),
                    key=f"arena_{comparison['run_id']}_{index}",
                )


def _render_benchmark(
    *,
    settings: Any,
    preferences: dict[str, Any],
    has_indexed_documents: bool,
) -> None:
    st.markdown("### Benchmark Dataset & Retrieval Quality")
    st.download_button(
        "Download Ground-Truth JSON Template",
        data=BENCHMARK_TEMPLATE,
        file_name="nexora_eval_template.json",
        mime="application/json",
    )
    if not has_indexed_documents:
        st.info("Index at least one PDF before evaluating retrieval quality.")

    uploaded = st.file_uploader(
        "Upload benchmark ground truth (.json or .csv)",
        type=["json", "csv"],
        key="eval_dataset_uploader",
    )
    if uploaded is not None:
        try:
            cases = _parse_eval_file(uploaded.name, uploaded.getvalue())
        except Exception as exc:
            st.session_state.pop("nx_staged_eval_cases", None)
            st.error(f"Invalid benchmark file: {exc}")
        else:
            st.session_state["nx_staged_eval_cases"] = [case.model_dump() for case in cases]
            st.session_state["nx_staged_eval_name"] = uploaded.name
            st.success(f"Validated {len(cases)} case(s) from {uploaded.name}.")

    staged_data: list[dict[str, Any]] = st.session_state.get("nx_staged_eval_cases", [])
    staged_cases = [EvalCase.model_validate(item) for item in staged_data]
    if staged_cases:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Question": case.question,
                        "Expected File": case.expected_filename or case.expected_doc_id or "—",
                        "Page": case.expected_page if case.expected_page is not None else "—",
                        "Keywords": ", ".join(case.expected_keywords),
                    }
                    for case in staged_cases
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    config_col, run_col = st.columns([1.2, 1.0], gap="large")
    with config_col:
        strategies = st.multiselect(
            "Retrieval Strategies",
            options=DEFAULT_STRATEGIES,
            default=DEFAULT_STRATEGIES,
        )
        top_k = st.slider("Evaluation Top-K", min_value=1, max_value=10, value=5)
    with run_col:
        st.markdown("#### Measured Metrics")
        st.caption("Recall@K · Precision@K · MRR · nDCG@K · measured retrieval latency")
        run_clicked = st.button(
            "Execute Evaluation Suite",
            type="primary",
            width="stretch",
            disabled=not staged_cases or not strategies or not has_indexed_documents,
        )

    if run_clicked:
        pipeline = get_rag_pipeline(settings, preferences)
        try:
            with st.spinner("Evaluating retrieval against supplied ground truth..."):
                report = RAGEvaluator(
                    retriever=pipeline.retriever,
                    reranker=pipeline.reranker,
                    database=pipeline.database,
                ).evaluate(
                    staged_cases,
                    dataset_name=st.session_state.get("nx_staged_eval_name", "uploaded benchmark"),
                    strategies=strategies,
                    top_k=top_k,
                )
                _persist_report(report, pipeline.database)
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
        else:
            st.session_state["nx_latest_eval_report"] = report.model_dump()
            st.success(f"Saved evaluation run {report.run_id}.")
            st.rerun()

    report_data = st.session_state.get("nx_latest_eval_report")
    if report_data:
        st.markdown("#### Latest Run Metrics")
        st.dataframe(
            pd.DataFrame(report_data["summary_metrics"]),
            width="stretch",
            hide_index=True,
        )


def _render_saved_runs(eval_runs: list[dict[str, Any]]) -> None:
    st.markdown("### Persisted Evaluation Results")
    if not eval_runs:
        render_empty_state(
            title="No Evaluation Results Yet",
            description=(
                "Run the RAG-vs-LLM comparison or upload a ground-truth benchmark to persist "
                "measured results here."
            ),
            icon="flask",
            badge="Awaiting Evaluation Runs",
        )
        return

    labels = {
        f"{run['dataset_name']} · {run['created_at'][:19]} · {run['run_id'][:8]}": run
        for run in eval_runs
    }
    selected_label = st.selectbox("Saved Run", list(labels))
    selected = labels[selected_label]
    st.caption(
        f"Run {selected['run_id']} · strategies: {', '.join(selected['strategies'])} · "
        f"Top-K: {selected['top_k']}"
    )
    metrics = pd.DataFrame(
        [{"Strategy": name, **values} for name, values in selected["summary_metrics"].items()]
    )
    visible_metrics = [
        column
        for column in metrics.columns
        if column == "Strategy" or not metrics[column].isna().all()
    ]
    st.dataframe(metrics[visible_metrics], width="stretch", hide_index=True)

    case_results = selected.get("case_results", [])
    if case_results:
        st.markdown("#### Per-Question Results")
        case_frame = pd.DataFrame(case_results)
        display_columns = [
            column
            for column in (
                "question",
                "strategy",
                "recall_at_k",
                "precision_at_k",
                "reciprocal_rank",
                "ndcg_at_k",
                "relevant_chunk_count",
                "latency_ms",
                "evidence_found",
                "citation_count",
                "retrieved",
            )
            if column in case_frame.columns
        ]
        st.dataframe(case_frame[display_columns], width="stretch", hide_index=True)

    chart_columns = [
        column
        for column in ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")
        if column in metrics.columns
    ]
    if chart_columns:
        melted = metrics.melt(
            id_vars=["Strategy"],
            value_vars=chart_columns,
            var_name="Metric",
            value_name="Score",
        )
        fig = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Strategy",
            barmode="group",
            color_discrete_sequence=["#38BDF8", "#F59E0B", "#8B5CF6", "#10B981"],
        )
        fig.update_yaxes(range=[0, 1.05])
        plotly_dark_layout(fig, title=f"Measured Retrieval Scorecard — {selected['dataset_name']}")
        st.plotly_chart(fig, width="stretch")


def render_page() -> None:
    """Render the real RAG comparison and retrieval evaluation workspace."""
    settings = get_settings()
    preferences = get_model_preferences(settings)
    snapshot = load_workspace_snapshot(settings)
    indexed = snapshot.indexed_documents > 0
    source_paths = {
        str(doc["doc_id"]): str(doc["file_path"])
        for doc in snapshot.documents
        if doc.get("status") == "indexed" and doc.get("file_path")
    }

    render_hero_banner(
        badge="Grounding & Retrieval Evaluation",
        title="RAG Evaluation Lab",
        subtitle=(
            "Compare a normal Ollama response with evidence-grounded RAG, or benchmark real "
            "retrieval rankings against your supplied ground truth."
        ),
        icon="flask",
    )
    tab_arena, tab_metrics, tab_results = st.tabs(
        ["RAG vs Normal LLM", "Retrieval Quality", "Saved Results"]
    )
    with tab_arena:
        _render_rag_vs_llm(
            settings=settings,
            preferences=preferences,
            has_indexed_documents=indexed,
            source_paths=source_paths,
        )
    with tab_metrics:
        _render_benchmark(
            settings=settings,
            preferences=preferences,
            has_indexed_documents=indexed,
        )
    with tab_results:
        _render_saved_runs(snapshot.eval_runs)
