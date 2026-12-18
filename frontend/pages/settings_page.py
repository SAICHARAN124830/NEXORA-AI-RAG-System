"""Page 7: Settings — Live Ollama model configuration and interactive UI appearance controls."""

from __future__ import annotations

import streamlit as st

from config import get_settings
from frontend.components import (
    render_hero_banner,
    render_info_card,
    render_status_pill,
)
from frontend.state import (
    get_appearance_config,
    get_cached_ollama_probe,
    get_model_preferences,
    set_appearance_config,
)
from frontend.styles import ACCENT_PRESETS, GLASS_PRESETS, AppearanceConfig


def render_page() -> None:
    """Render Model Settings and Appearance Settings."""
    settings = get_settings()
    prefs = get_model_preferences(settings)
    appearance = get_appearance_config()

    render_hero_banner(
        badge="System Configuration & Theme Engine",
        title="Settings",
        subtitle=(
            "Inspect environment-backed model defaults from config.py, probe live Ollama connectivity, "
            "and customize the NEXORA AI glassmorphism theme in real time."
        ),
        icon="settings",
    )

    col_model, col_ui = st.columns(2, gap="large")

    with col_model:
        st.markdown("### Model & Retrieval Settings")

        ollama_url = st.text_input("Ollama Base URL", value=str(prefs["ollama_base_url"]))
        ollama_model = st.text_input("Ollama Model Name", value=str(prefs["ollama_model"]))
        temperature = st.slider(
            "Generation Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(prefs["temperature"]),
            step=0.05,
        )
        default_strategy = st.selectbox(
            "Default Retrieval Strategy",
            options=["hybrid", "dense", "bm25"],
            index=["hybrid", "dense", "bm25"].index(str(prefs["retrieval_strategy"])),
        )
        top_k = st.slider(
            "Final Context Top-K",
            min_value=1,
            max_value=15,
            value=int(prefs["top_k"]),
        )
        use_reranker = st.toggle(
            "Enable Cross-Encoder Reranking", value=bool(prefs["use_reranker"])
        )

        c_save, c_probe = st.columns(2)
        with c_save:
            if st.button("Apply Session Model Settings", width="stretch"):
                st.session_state["ui_model_prefs"] = {
                    **prefs,
                    "ollama_base_url": ollama_url.strip() or settings.ollama_base_url,
                    "ollama_model": ollama_model.strip() or settings.ollama_model,
                    "temperature": temperature,
                    "retrieval_strategy": default_strategy,
                    "top_k": top_k,
                    "use_reranker": use_reranker,
                }
                st.success("Session model preferences updated.")
                st.rerun()
        with c_probe:
            if st.button("Test Ollama Connection", width="stretch", type="secondary"):
                probe = get_cached_ollama_probe(ollama_url, ollama_model, force_refresh=True)
                if probe.reachable and probe.model_available:
                    st.success(f"Connected to Ollama. Model `{probe.configured_model}` is ready.")
                elif probe.reachable:
                    st.warning(
                        probe.error or "Ollama reachable, but configured model was not found."
                    )
                else:
                    st.error(probe.error or "Unable to reach Ollama.")

        probe = get_cached_ollama_probe(prefs["ollama_base_url"], prefs["ollama_model"])
        probe_pill = (
            render_status_pill("CONNECTED", "ok")
            if (probe.reachable and probe.model_available)
            else (
                render_status_pill("MODEL MISSING", "warn")
                if probe.reachable
                else render_status_pill("OFFLINE", "err")
            )
        )
        render_info_card(
            title="Environment Defaults (.env / config.py)",
            body_html=(
                f"<div><strong>Ollama Status:</strong> {probe_pill}</div>"
                f"<div><strong>Embeddings:</strong> <code>{settings.embedding_model}</code></div>"
                f"<div><strong>Reranker:</strong> <code>{settings.reranker_model}</code></div>"
                f"<div><strong>Chunk Window:</strong> <code>{settings.chunk_min_tokens}–{settings.chunk_max_tokens}</code> tokens "
                f"(overlap <code>{settings.chunk_overlap_tokens}</code>)</div>"
                f"<div style='margin-top:0.4rem;color:#94A3B8;font-size:0.8rem;'>"
                f"Persistent secrets and environment-wide values belong in <code>.env</code> outside source code.</div>"
            ),
            icon="cpu",
            pill_text="ACTIVE",
            pill_variant="purple",
        )

    with col_ui:
        st.markdown("### Appearance Settings")

        accent_options = list(ACCENT_PRESETS.keys())
        glass_options = list(GLASS_PRESETS.keys())

        selected_accent = st.selectbox(
            "Gradient Accent Preset",
            options=accent_options,
            index=accent_options.index(appearance.accent_preset)
            if appearance.accent_preset in accent_options
            else 0,
        )
        selected_glass = st.select_slider(
            "Glassmorphism Frost Intensity",
            options=glass_options,
            value=appearance.glass_intensity
            if appearance.glass_intensity in glass_options
            else "Balanced",
        )
        compact_density = st.toggle(
            "Compact Card Density",
            value=appearance.compact_density,
            help="Reduces card and hero padding for higher information density.",
        )
        reduced_motion = st.toggle(
            "Reduced Motion Animations",
            value=appearance.reduced_motion,
            help="Disables card hover lift and entrance animations.",
        )

        a_apply, a_reset = st.columns(2)
        with a_apply:
            if st.button("Apply Appearance", width="stretch"):
                set_appearance_config(
                    AppearanceConfig(
                        accent_preset=selected_accent,
                        glass_intensity=selected_glass,
                        compact_density=compact_density,
                        reduced_motion=reduced_motion,
                    )
                )
                st.rerun()
        with a_reset:
            if st.button("Reset Theme Defaults", width="stretch", type="secondary"):
                set_appearance_config(AppearanceConfig())
                st.rerun()

        render_info_card(
            title="Live Theme Preview",
            body_html=(
                f"<div><strong>Active Accent:</strong> <code>{appearance.accent_preset}</code></div>"
                f"<div><strong>Glass Frost:</strong> <code>{appearance.glass_intensity}</code></div>"
                f"<div><strong>Density:</strong> <code>{'Compact' if appearance.compact_density else 'Comfortable'}</code></div>"
                f"<div><strong>Animations:</strong> <code>{'Reduced' if appearance.reduced_motion else 'Smooth'}</code></div>"
            ),
            icon="sparkles",
            pill_text="LIVE CSS",
            pill_variant="info",
        )
