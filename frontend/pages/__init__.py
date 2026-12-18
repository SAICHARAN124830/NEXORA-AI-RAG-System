"""Streamlit page modules for NEXORA AI."""

from frontend.pages.ai_knowledge_chat import render_page as render_ai_knowledge_chat
from frontend.pages.document_comparison import render_page as render_document_comparison
from frontend.pages.document_library import render_page as render_document_library
from frontend.pages.knowledge_analytics import render_page as render_knowledge_analytics
from frontend.pages.overview_dashboard import render_page as render_overview_dashboard
from frontend.pages.rag_evaluation_lab import render_page as render_rag_evaluation_lab
from frontend.pages.settings_page import render_page as render_settings_page

__all__ = [
    "render_ai_knowledge_chat",
    "render_document_comparison",
    "render_document_library",
    "render_knowledge_analytics",
    "render_overview_dashboard",
    "render_rag_evaluation_lab",
    "render_settings_page",
]
