"""Page 5: Knowledge Analytics — Real document, chunk, and retrieval statistics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import get_settings
from frontend.components import (
    plotly_dark_layout,
    render_empty_state,
    render_hero_banner,
    render_kpi_grid,
)
from frontend.state import load_workspace_snapshot


def render_page() -> None:
    """Render Knowledge Analytics backed strictly by real SQLite data."""
    settings = get_settings()
    snapshot = load_workspace_snapshot(settings)

    render_hero_banner(
        badge="Real Corpus & Telemetry Intelligence",
        title="Knowledge Analytics",
        subtitle=(
            "Live statistics computed strictly from persisted documents, chunk token counts, "
            "and retrieval telemetry—zero synthetic charts or placeholder metrics."
        ),
        icon="analytics",
    )

    grounded_rate = (
        f"{(snapshot.grounded_queries / snapshot.total_rag_queries) * 100:.1f}%"
        if snapshot.total_rag_queries > 0
        else "—"
    )
    avg_lat = f"{snapshot.avg_latency_ms:.0f} ms" if snapshot.avg_latency_ms is not None else "—"

    render_kpi_grid(
        [
            {
                "label": "Total Documents",
                "value": str(snapshot.total_documents),
                "sub": f"{snapshot.indexed_documents} indexed",
                "icon": "documents",
                "color": "#8B5CF6",
            },
            {
                "label": "Total Chunks",
                "value": f"{snapshot.total_chunks:,}",
                "sub": f"{snapshot.total_tokens:,} tokens",
                "icon": "layers",
                "color": "#38BDF8",
            },
            {
                "label": "RAG Queries",
                "value": f"{snapshot.total_rag_queries:,}",
                "sub": f"Grounded rate: {grounded_rate}",
                "icon": "chat",
                "color": "#10B981",
            },
            {
                "label": "Mean Latency",
                "value": avg_lat,
                "sub": "Embedding + retrieval + rerank + generation",
                "icon": "clock",
                "color": "#A78BFA",
            },
        ]
    )

    # 1. Document Statistics
    st.markdown("### 1. Document Statistics")
    indexed_docs = [d for d in snapshot.documents if d.get("status") == "indexed"]
    if indexed_docs:
        doc_df = pd.DataFrame(indexed_docs)
        c1, c2 = st.columns([1.3, 1.0], gap="large")
        with c1:
            fig_doc = px.bar(
                doc_df,
                x="filename",
                y="chunk_count",
                text="page_count",
                color_discrete_sequence=["#8B5CF6"],
            )
            fig_doc.update_traces(texttemplate="%{text} pg", textposition="outside")
            fig_doc.update_xaxes(title="Document")
            fig_doc.update_yaxes(title="Indexed Chunks")
            plotly_dark_layout(fig_doc, title="Indexed Chunks & Pages per Document")
            st.plotly_chart(fig_doc, width="stretch")
        with c2:
            cols = [
                c
                for c in ["filename", "page_count", "chunk_count", "total_tokens", "status"]
                if c in doc_df.columns
            ]
            st.dataframe(doc_df[cols], width="stretch", hide_index=True)
    else:
        render_empty_state(
            title="No Document Statistics Available",
            description="Per-document page counts, chunk counts, and token volumes appear here once PDFs are indexed in SQLite.",
            icon="documents",
            badge="Awaiting Real Documents",
        )

    # 2. Chunk Statistics
    st.markdown("### 2. Chunk Statistics")
    if snapshot.chunk_tokens:
        chunk_df = pd.DataFrame(snapshot.chunk_tokens)
        c_left, c_right = st.columns([1.4, 1.0], gap="large")
        with c_left:
            fig_hist = px.histogram(
                chunk_df,
                x="token_count",
                color="filename",
                nbins=20,
                color_discrete_sequence=["#38BDF8", "#8B5CF6", "#10B981", "#F59E0B"],
            )
            fig_hist.update_xaxes(title="Tokens per Chunk (Target: 300–800)")
            fig_hist.update_yaxes(title="Chunk Count")
            plotly_dark_layout(fig_hist, title="Chunk Token-Length Distribution")
            st.plotly_chart(fig_hist, width="stretch")
        with c_right:
            summary_df = (
                chunk_df.groupby("filename", as_index=False)["token_count"]
                .agg(["count", "min", "mean", "max"])
                .reset_index()
            )
            summary_df["mean"] = summary_df["mean"].round(1)
            st.dataframe(summary_df, width="stretch", hide_index=True)
    else:
        render_empty_state(
            title="No Chunk Statistics Available",
            description="Token distribution histograms (verifying 300–800 token chunk bounds) populate from stored chunks.",
            icon="layers",
            badge="Awaiting Chunk Data",
        )

    # 3. Retrieval Statistics
    st.markdown("### 3. Retrieval Statistics")
    if snapshot.recent_latencies or snapshot.citation_hotspots:
        r1, r2 = st.columns(2, gap="large")
        with r1:
            if snapshot.recent_latencies:
                lat_df = pd.DataFrame(snapshot.recent_latencies)
                lat_df["query"] = [f"Q{i + 1}" for i in range(len(lat_df))]
                lat_df["embedding_retrieval_ms"] = lat_df["embed_ms"] + lat_df["retrieve_ms"]
                fig_lat = go.Figure()
                for field, label, color in [
                    ("embedding_retrieval_ms", "Embedding + Hybrid Retrieval", "#38BDF8"),
                    ("rerank_ms", "Rerank", "#F59E0B"),
                    ("llm_ms", "Ollama LLM", "#10B981"),
                ]:
                    fig_lat.add_bar(
                        name=label, x=lat_df["query"], y=lat_df[field], marker_color=color
                    )
                fig_lat.update_layout(barmode="stack")
                fig_lat.update_yaxes(title="Latency (ms)")
                plotly_dark_layout(fig_lat, title="Query Latency Breakdown")
                st.plotly_chart(fig_lat, width="stretch")
        with r2:
            if snapshot.citation_hotspots:
                cit_df = pd.DataFrame(snapshot.citation_hotspots)
                cit_df["source"] = cit_df["filename"] + " · p." + cit_df["page_start"].astype(str)
                fig_cit = px.bar(
                    cit_df,
                    x="hit_count",
                    y="source",
                    orientation="h",
                    color_discrete_sequence=["#38BDF8"],
                )
                fig_cit.update_yaxes(title="", autorange="reversed")
                fig_cit.update_xaxes(title="Citation Hits")
                plotly_dark_layout(fig_cit, title="Most Cited Document Pages")
                st.plotly_chart(fig_cit, width="stretch")
    else:
        render_empty_state(
            title="No Retrieval Telemetry Recorded",
            description=(
                "Measured embedding + retrieval, reranking, generation latencies and page citation "
                "hotspots are persisted as real AI Knowledge Chat queries are answered."
            ),
            icon="analytics",
            badge="Awaiting Query Telemetry",
        )
