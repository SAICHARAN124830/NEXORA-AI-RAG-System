"""Reusable glassmorphism UI components for NEXORA AI."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

from config import Settings
from frontend.icons import svg_icon
from frontend.state import OllamaProbe, WorkspaceSnapshot


def render_hero_banner(
    *,
    badge: str,
    title: str,
    subtitle: str,
    icon: str = "sparkles",
) -> None:
    """Render a futuristic glassmorphism hero header."""
    icon_html = svg_icon(icon, size=15, color="#38BDF8")
    st.markdown(
        f"""
        <div class="nx-hero">
            <div class="nx-hero-badge">{icon_html}<span>{escape(badge)}</span></div>
            <h1 class="nx-hero-title">{escape(title)}</h1>
            <p class="nx-hero-subtitle">{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(items: list[dict[str, str]]) -> None:
    """Render a responsive CSS grid of glassmorphism KPI cards."""
    cards: list[str] = []
    for item in items:
        icon_html = svg_icon(
            item.get("icon", "analytics"), size=15, color=item.get("color", "#38BDF8")
        )
        sub_html = f'<div class="nx-kpi-sub">{escape(item["sub"])}</div>' if item.get("sub") else ""
        cards.append(
            f'<div class="nx-kpi"><div class="nx-kpi-label">{icon_html}'
            f"<span>{escape(item['label'])}</span></div>"
            f'<div class="nx-kpi-value">{escape(str(item["value"]))}</div>'
            f"{sub_html}</div>"
        )
    st.html(f'<div class="nx-kpi-grid">{"".join(cards)}</div>')


def render_empty_state(
    *,
    title: str,
    description: str,
    icon: str = "documents",
    badge: str | None = None,
) -> None:
    """Render a clean futuristic empty state container when no real data exists."""
    badge_html = (
        f'<div style="margin-top:0.85rem;"><span class="nx-pill nx-pill-info">{escape(badge)}</span></div>'
        if badge
        else ""
    )
    st.markdown(
        f"""
        <div class="nx-empty">
            <div class="nx-empty-icon">{svg_icon(icon, size=22, color="#38BDF8")}</div>
            <div class="nx-empty-title">{escape(title)}</div>
            <div class="nx-empty-body">{escape(description)}</div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(
    *,
    title: str,
    body_html: str,
    icon: str = "sparkles",
    pill_text: str | None = None,
    pill_variant: str = "purple",
) -> None:
    """Render a reusable glassmorphism card with header icon and optional status pill."""
    pill_html = (
        f'<span class="nx-pill nx-pill-{escape(pill_variant)}">{escape(pill_text)}</span>'
        if pill_text
        else ""
    )
    st.markdown(
        f"""
        <div class="nx-card">
            <div class="nx-card-header">
                <div class="nx-card-title">{svg_icon(icon, size=17, color="#A78BFA")}<span>{escape(title)}</span></div>
                {pill_html}
            </div>
            <div style="color:#CBD5E1;font-size:0.88rem;line-height:1.6;">
                {body_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_pill(label: str, variant: str = "info") -> str:
    """Build an inline HTML status pill (`ok`, `warn`, `info`, `purple`, `err`)."""
    return f'<span class="nx-pill nx-pill-{escape(variant)}">{escape(label)}</span>'


def render_document_card(doc: dict[str, Any]) -> None:
    """Render a real document entry card from SQLite metadata."""
    status = str(doc.get("status", "pending")).lower()
    variant_map = {
        "indexed": "ok",
        "processing": "info",
        "pending": "warn",
        "failed": "err",
    }
    variant = variant_map.get(status, "info")
    filename = escape(str(doc.get("filename", "Unknown PDF")))
    pages = int(doc.get("page_count") or 0)
    chunks = int(doc.get("chunk_count") or 0)
    tokens = int(doc.get("total_tokens") or 0)
    created = escape(str(doc.get("created_at", ""))[:19].replace("T", " "))

    st.markdown(
        f"""
        <div class="nx-card" style="padding:0.9rem 1.15rem;margin-bottom:0.7rem;">
            <div class="nx-card-header" style="margin-bottom:0.35rem;">
                <div class="nx-card-title">{svg_icon("documents", size=16, color="#38BDF8")}<span>{filename}</span></div>
                {render_status_pill(status.upper(), variant)}
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:1.1rem;font-size:0.8rem;color:#94A3B8;font-family:'JetBrains Mono',monospace;">
                <span>Pages: <strong style="color:#E2E8F0;">{pages}</strong></span>
                <span>Chunks: <strong style="color:#E2E8F0;">{chunks}</strong></span>
                <span>Tokens: <strong style="color:#E2E8F0;">{tokens:,}</strong></span>
                <span>Added: <strong style="color:#CBD5E1;">{created or "—"}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_citation_item(citation: dict[str, Any]) -> None:
    """Render a single verified citation card in the AI Knowledge Chat panel."""
    filename = escape(str(citation.get("filename", "Document")))
    p_start = int(citation.get("page_start") or 1)
    p_end = int(citation.get("page_end") or p_start)
    page_text = f"p. {p_start}" if p_start == p_end else f"pp. {p_start}-{p_end}"
    snippet = escape(str(citation.get("snippet", "")))
    score = citation.get("rerank_score")
    score_html = (
        f'<span class="nx-pill nx-pill-purple">Score {score:.2f}</span>'
        if score is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="nx-cite-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:0.4rem;">
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:#7DD3FC;font-weight:600;">
                    {svg_icon("documents", size=13, color="#38BDF8")} {filename} · {page_text}
                </span>
                {score_html}
            </div>
            <div style="font-size:0.82rem;color:#CBD5E1;line-height:1.5;">{snippet}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_evidence(
    citation: dict[str, Any],
    *,
    source_path: str | None,
    key: str,
) -> None:
    """Render a retrieved excerpt with page provenance and original-PDF access."""
    filename = str(citation["filename"])
    page_start = int(citation["page_start"])
    page_end = int(citation["page_end"])
    page_label = f"p. {page_start}" if page_start == page_end else f"pp. {page_start}–{page_end}"
    with st.expander(f"{filename} · {page_label}"):
        st.caption("Retrieved supporting evidence")
        st.text(str(citation["snippet"]))
        rerank_score = citation.get("rerank_score")
        if rerank_score is not None:
            st.caption(f"Cross-encoder relevance: {float(rerank_score):.3f}")

        if source_path is None:
            st.warning("The source document is no longer available in the library.")
            return
        path = Path(source_path)
        if not path.is_file():
            st.warning("The original PDF file could not be found.")
            return
        st.download_button(
            "Open or download original PDF",
            data=path.read_bytes(),
            file_name=filename,
            mime="application/pdf",
            key=f"source_pdf_{key}",
        )


def render_sidebar_brand() -> None:
    """Render the NEXORA AI sidebar brand above the page navigation."""
    st.sidebar.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:11px;padding:0.25rem 0 0.75rem 0;">
            <div style="width:38px;height:38px;border-radius:11px;
                        background:linear-gradient(135deg,#7C3AED,#2563EB);
                        display:flex;align-items:center;justify-content:center;
                        box-shadow:0 8px 22px rgba(124,58,237,0.42);">
                {svg_icon("sparkles", size=20, color="#FFFFFF")}
            </div>
            <div>
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:800;font-size:1.1rem;color:#F8FAFC;line-height:1.1;">
                    NEXORA AI
                </div>
                <div style="font-size:0.70rem;color:#38BDF8;letter-spacing:0.06em;font-weight:600;">
                    RESEARCH ASSISTANT
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(
    *,
    settings: Settings,
    snapshot: WorkspaceSnapshot,
    ollama_probe: OllamaProbe,
) -> None:
    """Render live workspace and Ollama telemetry in the sidebar."""
    if ollama_probe.reachable and ollama_probe.model_available:
        llm_badge = (
            '<span class="nx-pill nx-pill-ok"><span class="nx-dot-live"></span> Ollama Ready</span>'
        )
    elif ollama_probe.reachable:
        llm_badge = '<span class="nx-pill nx-pill-warn"><span class="nx-dot-muted"></span> Model Missing</span>'
    else:
        llm_badge = '<span class="nx-pill nx-pill-err">Ollama Offline</span>'

    readiness = snapshot.readiness
    backend_label = (
        "All Stages Ready" if (readiness and readiness.all_ready) else "UI Active · Backend Pending"
    )
    backend_pill = "ok" if (readiness and readiness.all_ready) else "info"

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        <div class="nx-card" style="padding:0.9rem 1rem;margin-bottom:0.5rem;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">
                <span style="font-size:0.74rem;font-weight:700;letter-spacing:0.06em;color:#94A3B8;">WORKSPACE TELEMETRY</span>
                {llm_badge}
            </div>
            <div style="font-size:0.79rem;color:#CBD5E1;line-height:1.65;">
                <div>Documents: <strong style="color:#F8FAFC;">{snapshot.total_documents}</strong></div>
                <div>Indexed Chunks: <strong style="color:#F8FAFC;">{snapshot.total_chunks}</strong></div>
                <div>LLM: <code style="color:#C4B5FD;">{escape(ollama_probe.configured_model)}</code></div>
                <div style="margin-top:0.45rem;">{render_status_pill(backend_label, backend_pill)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand_and_status(
    *,
    settings: Settings,
    snapshot: WorkspaceSnapshot,
    ollama_probe: OllamaProbe,
) -> None:
    """Render the sidebar brand and live system telemetry."""
    render_sidebar_brand()
    render_sidebar_status(settings=settings, snapshot=snapshot, ollama_probe=ollama_probe)


def plotly_dark_layout(fig: Any, *, title: str = "", height: int = 350) -> Any:
    """Style a Plotly figure with transparent dark navy glass aesthetics."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=15, color="#F8FAFC"),
        ),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.48)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=32, r=20, t=44, b=36),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
        legend=dict(
            bgcolor="rgba(15,23,42,0.68)",
            bordercolor="rgba(139,92,246,0.28)",
            borderwidth=1,
        ),
    )
    return fig
