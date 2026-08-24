"""
Reusable UI component renderers for the Avatar Bengali TTS Streamlit interface.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any, Optional
from src.core.base_adapter import AudioResult, ModelConfig
from src.db.database import Database


def render_hero_banner():
    """Render top hero banner with branding and quick stats."""
    st.markdown("""
        <div class="hero-banner">
            <div class="hero-title">🎙️ Avatar TTS — Bengali Speech Studio</div>
            <div class="hero-subtitle">
                Comprehensive benchmarking and side-by-side evaluation suite for Bengali Text-to-Speech models (Cloud APIs & Local Checkpoints).
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_model_badge(model_type: str, provider: str, cost: float):
    """Render HTML badge pills for model metadata."""
    type_badge = f'<span class="badge badge-local">Local Checkpoint</span>' if model_type == "local" else f'<span class="badge badge-api">Cloud API</span>'
    cost_badge = f'<span class="badge badge-free">Free</span>' if cost == 0 else f'<span class="badge badge-cloud">${cost:.2f}/1M char</span>'
    
    return f"""
        <div style="display: inline-flex; gap: 6px; align-items: center; margin-bottom: 6px;">
            {type_badge}
            {cost_badge}
            <span style="color: #94a3b8; font-size: 0.8rem;">({provider})</span>
        </div>
    """


def render_result_card(result: AudioResult, config: Optional[ModelConfig], db: Database, card_index: int = 0):
    """
    Render a rich result card for a synthesized audio output including:
    - Audio player
    - Metrics chip bar (Latency, Duration, RTF, Cost)
    - Download button
    - Interactive 5-star subjective rating widget
    """
    with st.container():
        # Header with Model Name and Badges
        col_title, col_status = st.columns([3, 1])
        with col_title:
            st.markdown(f"### {result.model_name}")
            st.markdown(render_model_badge(result.model_type, result.provider, result.estimated_cost), unsafe_allow_html=True)
            if config and config.description:
                st.caption(config.description)

        with col_status:
            if result.success:
                st.markdown('<span class="status-success">✅ Succeeded</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="status-error">❌ Failed</span>', unsafe_allow_html=True)

        if not result.success:
            st.error(f"**Error Details**: {result.error_message}")
            return

        # Metrics Chip Row
        st.markdown(f"""
            <div class="metric-chip-container">
                <div class="metric-chip">⚡ Latency: <strong>{result.latency_seconds:.3f}s</strong></div>
                <div class="metric-chip">⏱️ Duration: <strong>{result.duration_seconds:.2f}s</strong></div>
                <div class="metric-chip">📊 RTF: <strong>{result.real_time_factor:.2f}x</strong></div>
                <div class="metric-chip">🔊 Rate: <strong>{result.sample_rate} Hz</strong></div>
                <div class="metric-chip">💰 Est. Cost: <strong>${result.estimated_cost:.5f}</strong></div>
            </div>
        """, unsafe_allow_html=True)

        # Audio Player & Download
        col_audio, col_dl = st.columns([4, 1])
        with col_audio:
            if result.audio_bytes:
                st.audio(result.audio_bytes, format=f"audio/{result.format}")

        with col_dl:
            if result.audio_bytes:
                file_ext = result.format
                clean_name = result.model_id.replace(" ", "_")
                st.download_button(
                    label=f"⬇️ .{file_ext.upper()}",
                    data=result.audio_bytes,
                    file_name=f"{clean_name}_{int(result.timestamp)}.{file_ext}",
                    mime=f"audio/{file_ext}",
                    key=f"dl_{result.model_id}_{card_index}"
                )

        # Subjective Evaluation Rating Form
        run_id = result.metadata.get("run_id", f"temp_{result.model_id}_{card_index}")
        with st.expander("⭐ Rate Audio Quality (Subjective Evaluation)", expanded=False):
            with st.form(key=f"rate_form_{run_id}_{card_index}"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    nat = st.slider("Naturalness & Tone", 1, 5, 4, help="How human-like does the speech sound?", key=f"nat_{run_id}")
                with c2:
                    pron = st.slider("Bengali Pronunciation", 1, 5, 4, help="Accuracy of Bengali phonemes & conjuncts (Yuktakshar)", key=f"pron_{run_id}")
                with c3:
                    intel = st.slider("Intelligibility / Clarity", 1, 5, 5, help="How easily can words be understood?", key=f"intel_{run_id}")

                notes = st.text_input("Reviewer Notes (Optional)", placeholder="e.g. Good rhythm, slight metallic tone in high pitch", key=f"notes_{run_id}")
                tags = st.multiselect(
                    "Tag Observations",
                    ["Clear Pronunciation", "Natural Prosody", "Yuktakshar Glitch", "Robotic Pause", "Fast Cadence", "Good for Avatar Lip-Sync"],
                    key=f"tags_{run_id}"
                )

                submitted = st.form_submit_button("💾 Submit Rating")
                if submitted:
                    tags_str = ", ".join(tags)
                    db.save_rating(
                        run_id=run_id,
                        naturalness=nat,
                        pronunciation=pron,
                        intelligibility=intel,
                        notes=notes,
                        tags=tags_str
                    )
                    st.success("✅ Rating and evaluation logged to SQLite history!")


def render_comparison_table(results: Dict[str, AudioResult]):
    """Render a clean summary comparison dataframe for the active run."""
    rows = []
    for mid, r in results.items():
        rows.append({
            "Model": r.model_name,
            "Type": r.model_type.upper(),
            "Status": "✅ OK" if r.success else "❌ Error",
            "Latency (s)": f"{r.latency_seconds:.3f}" if r.success else "N/A",
            "Duration (s)": f"{r.duration_seconds:.2f}" if r.success else "N/A",
            "RTF (Speed)": f"{r.real_time_factor:.2f}x" if r.success else "N/A",
            "Sample Rate": f"{r.sample_rate} Hz" if r.success else "N/A",
            "Cost ($)": f"${r.estimated_cost:.5f}" if r.success else "N/A"
        })

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
