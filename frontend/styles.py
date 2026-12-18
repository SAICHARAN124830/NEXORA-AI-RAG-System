"""Design tokens and dynamic glassmorphism CSS engine for NEXORA AI."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

THEME_COLORS: dict[str, str] = {
    "bg_deep_navy": "#060913",
    "bg_navy": "#0B1120",
    "surface_glass": "rgba(15, 23, 42, 0.68)",
    "accent_purple": "#8B5CF6",
    "accent_purple_deep": "#6D28D9",
    "accent_electric_blue": "#38BDF8",
    "accent_royal_blue": "#2563EB",
    "status_emerald": "#10B981",
    "status_amber": "#F59E0B",
    "status_rose": "#F43F5E",
    "text_primary": "#F8FAFC",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
}

ACCENT_PRESETS: dict[str, dict[str, str]] = {
    "Cosmic Purple & Electric Blue": {
        "primary": "#8B5CF6",
        "primary_deep": "#6D28D9",
        "secondary": "#38BDF8",
        "secondary_deep": "#2563EB",
        "glow_a": "rgba(124, 58, 237, 0.24)",
        "glow_b": "rgba(56, 189, 248, 0.18)",
    },
    "Cyber Cyan & Indigo": {
        "primary": "#6366F1",
        "primary_deep": "#4338CA",
        "secondary": "#22D3EE",
        "secondary_deep": "#0284C7",
        "glow_a": "rgba(99, 102, 241, 0.24)",
        "glow_b": "rgba(34, 211, 238, 0.20)",
    },
    "Deep Violet & Neon Azure": {
        "primary": "#A855F7",
        "primary_deep": "#7E22CE",
        "secondary": "#60A5FA",
        "secondary_deep": "#1D4ED8",
        "glow_a": "rgba(168, 85, 247, 0.24)",
        "glow_b": "rgba(96, 165, 250, 0.19)",
    },
}

GLASS_PRESETS: dict[str, dict[str, str]] = {
    "Subtle": {"blur": "10px", "alpha": "0.55"},
    "Balanced": {"blur": "18px", "alpha": "0.68"},
    "High Frost": {"blur": "26px", "alpha": "0.78"},
}


@dataclass(frozen=True)
class AppearanceConfig:
    """User-configurable visual settings applied dynamically to CSS."""

    accent_preset: str = "Cosmic Purple & Electric Blue"
    glass_intensity: str = "Balanced"
    compact_density: bool = False
    reduced_motion: bool = False


def build_theme_css(appearance: AppearanceConfig | None = None) -> str:
    """Generate the complete NEXORA AI dark navy glassmorphism stylesheet."""
    cfg = appearance or AppearanceConfig()
    accent = ACCENT_PRESETS.get(cfg.accent_preset, ACCENT_PRESETS["Cosmic Purple & Electric Blue"])
    glass = GLASS_PRESETS.get(cfg.glass_intensity, GLASS_PRESETS["Balanced"])
    card_pad = "0.95rem 1.1rem" if cfg.compact_density else "1.25rem 1.45rem"
    hero_pad = "1.15rem 1.4rem" if cfg.compact_density else "1.55rem 1.85rem"
    anim_duration = "0s" if cfg.reduced_motion else "0.42s"
    hover_lift = "0px" if cfg.reduced_motion else "-3px"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {{
    --nx-bg-deep: #050814;
    --nx-bg-navy: #0B1120;
    --nx-surface: rgba(15, 23, 42, {glass["alpha"]});
    --nx-blur: {glass["blur"]};
    --nx-primary: {accent["primary"]};
    --nx-primary-deep: {accent["primary_deep"]};
    --nx-secondary: {accent["secondary"]};
    --nx-secondary-deep: {accent["secondary_deep"]};
    --nx-emerald: #10B981;
    --nx-amber: #F59E0B;
    --nx-rose: #F43F5E;
    --nx-text: #F8FAFC;
    --nx-text-secondary: #CBD5E1;
    --nx-text-muted: #94A3B8;
    --nx-border: rgba(139, 92, 246, 0.24);
    --nx-border-glow: rgba(56, 189, 248, 0.56);
}}

/* Global Dark Navy Canvas + Mesh + Ambient Radial Glow */
html, body, [data-testid="stAppViewContainer"] {{
    background-color: var(--nx-bg-deep) !important;
    background-image:
        radial-gradient(circle at 10% 8%, {accent["glow_a"]} 0%, transparent 42%),
        radial-gradient(circle at 90% 14%, {accent["glow_b"]} 0%, transparent 44%),
        radial-gradient(circle at 50% 95%, rgba(37, 99, 235, 0.14) 0%, transparent 48%),
        linear-gradient(rgba(148, 163, 184, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.03) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 100% 100%, 44px 44px, 44px 44px !important;
    color: var(--nx-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

[data-testid="stHeader"] {{
    background: rgba(5, 8, 20, 0.68) !important;
    backdrop-filter: blur(12px) !important;
    border-bottom: 1px solid rgba(139, 92, 246, 0.16);
}}

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(11, 17, 32, 0.97) 0%, rgba(5, 8, 20, 0.99) 100%) !important;
    border-right: 1px solid rgba(139, 92, 246, 0.24) !important;
}}

[data-testid="stSidebar"] * {{
    color: var(--nx-text-secondary);
}}

/* Sidebar active nav item glow */
[data-testid="stSidebarNavLink"][aria-current="page"],
a[data-testid="stSidebarNavLink"]:hover {{
    background: linear-gradient(90deg, rgba(139, 92, 246, 0.22), rgba(56, 189, 248, 0.14)) !important;
    border: 1px solid rgba(56, 189, 248, 0.34) !important;
    border-radius: 10px !important;
}}

h1, h2, h3, h4, .nx-heading {{
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
    color: var(--nx-text) !important;
}}

code, pre, .nx-mono {{
    font-family: 'JetBrains Mono', monospace !important;
}}

@keyframes nxFadeSlideUp {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes nxPulseDot {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }}
    50%      {{ box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }}
}}

/* Hero Banner */
.nx-hero {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(30, 27, 75, 0.78) 0%, rgba(15, 23, 42, 0.80) 58%, rgba(12, 74, 110, 0.50) 100%);
    backdrop-filter: blur(var(--nx-blur));
    -webkit-backdrop-filter: blur(var(--nx-blur));
    border: 1px solid rgba(139, 92, 246, 0.36);
    box-shadow: 0 20px 50px rgba(2, 6, 23, 0.62), inset 0 1px 0 rgba(255, 255, 255, 0.10);
    border-radius: 18px;
    padding: {hero_pad};
    margin-bottom: 1.35rem;
    animation: nxFadeSlideUp {anim_duration} cubic-bezier(0.16, 1, 0.3, 1) both;
}}

.nx-hero-badge {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #E0F2FE;
    background: linear-gradient(90deg, rgba(139, 92, 246, 0.34), rgba(56, 189, 248, 0.26));
    border: 1px solid rgba(56, 189, 248, 0.44);
    margin-bottom: 0.65rem;
}}

.nx-hero-title {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(1.45rem, 2.3vw, 2.15rem);
    font-weight: 800;
    margin: 0 0 0.35rem 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #DDD6FE 48%, var(--nx-secondary) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}

.nx-hero-subtitle {{
    margin: 0;
    color: var(--nx-text-secondary);
    font-size: 0.94rem;
    line-height: 1.55;
    max-width: 78ch;
}}

/* Glassmorphism Card */
.nx-card {{
    background: var(--nx-surface);
    backdrop-filter: blur(var(--nx-blur));
    -webkit-backdrop-filter: blur(var(--nx-blur));
    border: 1px solid var(--nx-border);
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    border-radius: 16px;
    padding: {card_pad};
    margin-bottom: 1rem;
    transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.22s ease, box-shadow 0.22s ease;
    animation: nxFadeSlideUp {anim_duration} ease-out both;
}}

.nx-card:hover {{
    transform: translateY({hover_lift});
    border-color: var(--nx-border-glow);
    box-shadow: 0 16px 40px rgba(56, 189, 248, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.11);
}}

.nx-card-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 0.65rem;
}}

.nx-card-title {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 0.98rem;
    color: var(--nx-text);
}}

/* Responsive KPI Grid */
.nx-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 0.95rem;
    margin-bottom: 1.3rem;
}}

.nx-kpi {{
    background: linear-gradient(155deg, rgba(22, 31, 56, 0.85) 0%, rgba(11, 17, 32, 0.88) 100%);
    backdrop-filter: blur(var(--nx-blur));
    border: 1px solid rgba(139, 92, 246, 0.26);
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.40), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    border-radius: 15px;
    padding: 1.05rem 1.2rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    animation: nxFadeSlideUp {anim_duration} ease-out both;
}}

.nx-kpi:hover {{
    transform: translateY({hover_lift});
    border-color: var(--nx-border-glow);
    box-shadow: 0 14px 32px rgba(139, 92, 246, 0.18);
}}

.nx-kpi-label {{
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--nx-text-muted);
    margin-bottom: 0.5rem;
}}

.nx-kpi-value {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.7rem;
    font-weight: 800;
    color: var(--nx-text);
    line-height: 1.15;
}}

.nx-kpi-sub {{
    margin-top: 0.35rem;
    font-size: 0.78rem;
    color: var(--nx-secondary);
}}

/* Empty State Card */
.nx-empty {{
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.64), rgba(30, 27, 75, 0.34));
    backdrop-filter: blur(var(--nx-blur));
    border: 1px dashed rgba(56, 189, 248, 0.36);
    border-radius: 16px;
    padding: 2rem 1.5rem;
    text-align: center;
    margin: 0.4rem 0 1rem 0;
    animation: nxFadeSlideUp {anim_duration} ease-out both;
}}

.nx-empty-icon {{
    width: 48px;
    height: 48px;
    margin: 0 auto 0.85rem auto;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.28), rgba(56, 189, 248, 0.22));
    border: 1px solid rgba(56, 189, 248, 0.38);
    display: flex;
    align-items: center;
    justify-content: center;
}}

.nx-empty-title {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--nx-text);
    margin-bottom: 0.35rem;
}}

.nx-empty-body {{
    color: var(--nx-text-muted);
    font-size: 0.88rem;
    line-height: 1.55;
    max-width: 56ch;
    margin: 0 auto;
}}

/* Status Pills & Citation Chips */
.nx-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}}

.nx-pill-ok {{
    color: #A7F3D0;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.42);
}}

.nx-pill-warn {{
    color: #FDE68A;
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.42);
}}

.nx-pill-info {{
    color: #BAE6FD;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.40);
}}

.nx-pill-purple {{
    color: #DDD6FE;
    background: rgba(139, 92, 246, 0.20);
    border: 1px solid rgba(139, 92, 246, 0.44);
}}

.nx-pill-err {{
    color: #FECDD3;
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(244, 63, 94, 0.42);
}}

.nx-dot-live {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    display: inline-block;
    animation: nxPulseDot 2s infinite;
}}

.nx-dot-muted {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #F59E0B;
    display: inline-block;
}}

/* Citation Item */
.nx-cite-card {{
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.65rem;
    transition: border-color 0.18s ease;
}}

.nx-cite-card:hover {{
    border-color: rgba(56, 189, 248, 0.62);
}}

/* Streamlit Native Controls Polishing */
.stButton > button, .stDownloadButton > button {{
    background: linear-gradient(135deg, var(--nx-primary) 0%, var(--nx-secondary-deep) 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(167, 139, 250, 0.44) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.16s ease, box-shadow 0.2s ease, opacity 0.2s ease !important;
}}

.stButton > button:hover:not(:disabled), .stDownloadButton > button:hover:not(:disabled) {{
    transform: translateY(-1px);
    box-shadow: 0 8px 24px rgba(139, 92, 246, 0.36) !important;
}}

.stButton > button:disabled {{
    background: rgba(30, 41, 59, 0.55) !important;
    color: rgba(148, 163, 184, 0.7) !important;
    border-color: rgba(148, 163, 184, 0.18) !important;
    cursor: not-allowed !important;
}}

.stButton > button[kind="secondary"] {{
    background: rgba(22, 31, 56, 0.78) !important;
    border: 1px solid rgba(139, 92, 246, 0.35) !important;
    color: #E2E8F0 !important;
}}

[data-testid="stFileUploader"] section {{
    background: rgba(15, 23, 42, 0.60) !important;
    border: 1.5px dashed rgba(56, 189, 248, 0.44) !important;
    border-radius: 14px !important;
}}

[data-testid="stExpander"] {{
    background: rgba(15, 23, 42, 0.58) !important;
    border: 1px solid rgba(139, 92, 246, 0.22) !important;
    border-radius: 12px !important;
}}

[data-testid="stChatMessage"] {{
    background: rgba(15, 23, 42, 0.66) !important;
    backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(139, 92, 246, 0.24) !important;
    border-radius: 16px !important;
    padding: 0.9rem 1.15rem !important;
}}

button[data-baseweb="tab"] {{
    color: var(--nx-text-muted) !important;
    font-weight: 600 !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--nx-secondary) !important;
    border-bottom-color: var(--nx-primary) !important;
}}

@media (max-width: 768px) {{
    .nx-hero {{ padding: 1.05rem 1.15rem; border-radius: 14px; }}
    .nx-card {{ padding: 0.9rem 1rem; border-radius: 13px; }}
    .nx-kpi-grid {{ grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }}
}}
</style>
"""


def inject_theme(appearance: AppearanceConfig | None = None) -> None:
    """Inject NEXORA AI custom CSS into the active Streamlit session."""
    st.markdown(build_theme_css(appearance), unsafe_allow_html=True)
