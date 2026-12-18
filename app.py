"""NEXORA AI Streamlit application entry point."""

from __future__ import annotations

import streamlit as st

from config import get_settings
from frontend.components import render_sidebar_brand, render_sidebar_status
from frontend.pages import (
    ai_knowledge_chat,
    document_comparison,
    document_library,
    document_summarization,
    knowledge_analytics,
    overview_dashboard,
    rag_evaluation_lab,
    settings_page,
)
from frontend.state import (
    get_appearance_config,
    get_cached_ollama_probe,
    get_model_preferences,
    load_workspace_snapshot,
)
from frontend.styles import inject_theme


def main() -> None:
    """Render the NEXORA AI workspace and its seven navigable pages."""
    settings = get_settings()
    st.set_page_config(
        page_title="NEXORA AI · Intelligent Document Research Assistant",
        page_icon=str(settings.resolved_assets_dir / "nexora_logo.svg"),
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_theme(get_appearance_config())
    snapshot = load_workspace_snapshot(settings)
    preferences = get_model_preferences(settings)
    ollama_probe = get_cached_ollama_probe(
        preferences["ollama_base_url"],
        preferences["ollama_model"],
    )

    render_sidebar_brand()
    pages = {
        "overview": st.Page(
            overview_dashboard.render_page,
            title="Overview",
            icon=":material/space_dashboard:",
            default=True,
        ),
        "library": st.Page(
            document_library.render_page,
            title="Document Library",
            icon=":material/folder_open:",
            url_path="document-library",
        ),
        "chat": st.Page(
            ai_knowledge_chat.render_page,
            title="AI Knowledge Chat",
            icon=":material/forum:",
            url_path="knowledge-chat",
        ),
        "compare": st.Page(
            document_comparison.render_page,
            title="Document Comparison",
            icon=":material/compare_arrows:",
            url_path="document-comparison",
        ),
        "summarize": st.Page(
            document_summarization.render_page,
            title="Document Summary",
            icon=":material/summarize:",
            url_path="document-summary",
        ),
        "analytics": st.Page(
            knowledge_analytics.render_page,
            title="Knowledge Analytics",
            icon=":material/query_stats:",
            url_path="knowledge-analytics",
        ),
        "eval": st.Page(
            rag_evaluation_lab.render_page,
            title="RAG Evaluation Lab",
            icon=":material/science:",
            url_path="evaluation-lab",
        ),
        "settings": st.Page(
            settings_page.render_page,
            title="Settings",
            icon=":material/settings:",
            url_path="settings",
        ),
    }
    st.session_state["_nx_pages"] = pages

    selected_page = st.navigation(
        {
            "WORKSPACE": [pages["overview"], pages["library"]],
            "RESEARCH": [pages["chat"], pages["compare"], pages["summarize"]],
            "INSIGHTS": [pages["analytics"], pages["eval"]],
            "PREFERENCES": [pages["settings"]],
        },
        position="sidebar",
    )
    render_sidebar_status(
        settings=settings,
        snapshot=snapshot,
        ollama_probe=ollama_probe,
    )
    selected_page.run()


if __name__ == "__main__":
    main()
