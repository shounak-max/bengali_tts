"""
Avatar TTS — Bengali Speech Studio & Evaluation Suite
Main Streamlit Application implementing multi-model side-by-side comparison,
subjective rating, objective metrics, and run history persistence.
"""

import os
import uuid
import streamlit as st
import pandas as pd
import altair as alt
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Set page config
st.set_page_config(
    page_title="Avatar TTS — Bengali Speech Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Internal module imports
from src.core.registry import ModelRegistry
from src.core.engine import TTSEngine
from src.db.database import Database
from src.utils.text_processor import TextProcessor
from src.ui.styles import get_custom_css
from src.ui.components import (
    render_hero_banner,
    render_result_card,
    render_comparison_table
)

# Apply custom dark theme & Bengali typography CSS
st.markdown(get_custom_css(), unsafe_allow_html=True)


# Initialize singleton instances
@st.cache_resource
def get_engine():
    registry = ModelRegistry.get_instance()
    db = Database(db_path="data/history.db")
    return TTSEngine(registry=registry, db=db, cache_dir="data/audio_cache")


engine = get_engine()
registry = engine.registry
db = engine.db

# Initialize session state for active results
if "active_results" not in st.session_state:
    st.session_state.active_results = {}
if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""
if "session_id" not in st.session_state:
    st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"

# Sidebar Configuration
st.sidebar.markdown("### 🎛️ Studio Controls")
model_type_filter = st.sidebar.selectbox(
    "Filter Model Type",
    ["All Models", "Local Models Only", "API Models Only"],
    index=0
)

# Map filter selection
type_query = None
if model_type_filter == "Local Models Only":
    type_query = "local"
elif model_type_filter == "API Models Only":
    type_query = "api"

available_models = registry.list_models(model_type=type_query, only_enabled=True)
model_options = {m.id: f"{m.name} ({m.type.upper()})" for m in available_models}

# Default selections
default_selection = [m.id for m in available_models if m.id in ["edge_bn_bashkar", "edge_bn_tanishaa", "mms_bengali_local", "gtts_bengali"]]
if not default_selection and available_models:
    default_selection = [available_models[0].id]

selected_model_ids = st.sidebar.multiselect(
    "Selected TTS Models",
    options=list(model_options.keys()),
    format_func=lambda x: model_options.get(x, x),
    default=default_selection,
    help="Select one or more models to synthesize and compare side-by-side."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Synthesis Settings")
speech_rate = st.sidebar.slider("Speech Rate / Speed", 0.5, 2.0, 1.0, 0.1, help="Speed adjustment multiplier")
speech_pitch = st.sidebar.slider("Voice Pitch Adjustment", -20, 20, 0, 2, help="Pitch shift in Hz (for supported models)")
parallel_gen = st.sidebar.checkbox("Parallel Generation", value=False, help="Run multiple models concurrently in background threads")

# IndicParler voice-description prompt (only shown when IndicParler is selected)
# Preset descriptions embed the literal keyword tokens IndicParler-Bengali was fine-tuned on.
# Preset descriptions embed named speakers (Aditi, Riya, Rashmi, Tapan, Arjun, Arnav)
# combined with literal emotion keyword tokens (Narration, Happy, Sad, News, Conversation, Surprise).
_INDIC_PARLER_PRESETS = {
    "😌 Calm & Clear (Aditi)": (
        "Aditi speaks in Bengali with Narration emotion, calm and clear, "
        "at a moderate pace. The recording is of very high quality with no background noise."
    ),
    "😊 Happy & Warm (Riya)": (
        "Riya speaks in Bengali with Happy emotion, warm and uplifting, "
        "at a moderate pace. High quality audio, no background noise."
    ),
    "😢 Sad & Soft (Rashmi)": (
        "Rashmi speaks in Bengali with Sad emotion, soft and slow delivery. "
        "The recording is of very high quality with no background noise."
    ),
    "📰 News Anchor (Tapan)": (
        "Tapan speaks in Bengali with News emotion, authoritative and professional, "
        "at a moderate pace. High quality studio recording, no background noise."
    ),
    "📖 Storyteller (Arjun)": (
        "Arjun speaks in Bengali with Narration emotion, expressive and dynamic delivery. "
        "High quality audio with no background noise."
    ),
    "⚡ Energetic & Fast (Arnav)": (
        "Arnav speaks in Bengali with Surprise emotion, fast-paced and high energy. "
        "High quality recording with no background noise."
    ),
    "🧘 Slow & Meditative (Aditi)": (
        "Aditi speaks in Bengali with Conversation emotion, slow and soothing, "
        "at a peaceful pace. High quality audio with no background noise."
    ),
    "✏️ Custom (Edit Below)": "",
}

if any("indic_parler" in mid for mid in selected_model_ids):
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎭 IndicParler Emotion & Voice Style")
    selected_preset_label = st.sidebar.selectbox(
        "Emotion / Style Preset",
        options=list(_INDIC_PARLER_PRESETS.keys()),
        index=0,
        help="Pick a preset emotion/style. Choose 'Custom' to write your own description.",
        key="indic_parler_preset"
    )
    preset_value = _INDIC_PARLER_PRESETS[selected_preset_label]

    indic_parler_description = st.sidebar.text_area(
        "Voice Description (auto-filled from preset, editable)",
        value=preset_value,
        height=100,
        help=(
            "IndicParler-TTS controls voice style via natural language. "
            "Describe speaker name, emotion, pace, and tone in English.\n"
            "Tip: include Bengali speaker names (Aditi, Riya, Rashmi, Tapan, Arjun, Arnav) for best results."
        ),
        key="indic_parler_desc"
    )
else:
    indic_parler_description = _INDIC_PARLER_PRESETS["😌 Calm & Clear (Aditi)"]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Session ID**: `{st.session_state.session_id}`")
st.sidebar.markdown(f"**Loaded Models**: `{len(available_models)}`")
st.sidebar.markdown(f"**Database**: `data/history.db`")

# Render Top Hero Banner
render_hero_banner()

# App Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🎙️ Studio & Comparison",
    "📊 Leaderboard & Metrics",
    "📜 Run History & Dataset",
    "⚙️ Model Registry & Health"
])

# ==============================================================================
# TAB 1: STUDIO & COMPARISON
# ==============================================================================
with tab1:
    col_input, col_meta = st.columns([3, 1])

    # Preset Text Loader
    sample_texts_dir = "data/sample_texts"
    preset_files = {
        "Custom Input": "",
        "📖 Rabindranath Tagore — Gitanjali (চিত্ত যেথা ভয়শূন্য)": "tagore_gitanjali.txt",
        "🔥 Kazi Nazrul Islam — Bidrohi (বল বীর)": "nazrul_bidrohi.txt",
        "🦆 Sukumar Ray — Abol Tabol (হাঁসজারু)": "sukumar_ray_aboltabol.txt",
        "📄 OCR Scanned Literature (বাংলা সাহিত্যের ইতিহাস)": "ocr_scanned_sample.txt"
    }

    with col_input:
        selected_preset = st.selectbox("📚 Load Preset Bengali Literature or OCR Passage", list(preset_files.keys()))
        
        default_text = "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির,\nজ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।"
        if selected_preset != "Custom Input" and preset_files[selected_preset]:
            preset_path = os.path.join(sample_texts_dir, preset_files[selected_preset])
            if os.path.exists(preset_path):
                with open(preset_path, "r", encoding="utf-8") as f:
                    default_text = f.read()

        # Text input area
        input_text = st.text_area(
            "Enter Bengali Text (Type, Paste, or Load Preset):",
            value=default_text,
            height=140,
            key="bengali_input_text",
            help="Unicode Bengali text to synthesize across selected TTS models."
        )

        # File uploader option
        uploaded_file = st.file_uploader("Or upload a .txt file", type=["txt"])
        if uploaded_file is not None:
            input_text = uploaded_file.read().decode("utf-8")
            st.info("Uploaded text loaded successfully into input buffer.")

    # Live Text Statistics
    stats = TextProcessor.get_stats(input_text)
    with col_meta:
        st.markdown("#### 📝 Text Diagnostics")
        st.metric("Characters", f"{stats['char_count']}")
        st.metric("Words", f"{stats['word_count']}")
        st.metric("Sentences", f"{stats['sentence_count']}")
        
        if stats['char_count'] > 0 and not stats['is_bengali']:
            st.warning("⚠️ Text appears to contain non-Bengali characters. Normalizer will clean unsupported symbols.")
        elif stats['char_count'] > 0:
            st.caption("✅ Bengali Unicode script verified.")

    # Action Buttons
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        generate_clicked = st.button("🚀 Generate & Compare Speech", type="primary", use_container_width=True)

    with col_info:
        if selected_model_ids:
            st.caption(f"Will synthesize with **{len(selected_model_ids)} selected models**: {', '.join([model_options.get(m, m) for m in selected_model_ids])}")
        else:
            st.warning("⚠️ Please select at least one TTS model in the sidebar.")

    # Generation Workflow
    if generate_clicked and input_text.strip() and selected_model_ids:
        st.markdown("---")
        st.markdown("### 🔄 Synthesis Progress")
        
        # Prepare parameters
        rate_str = f"{int((speech_rate - 1.0) * 100):+d}%"
        pitch_str = f"{speech_pitch:+d}Hz"
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = {}
        total = len(selected_model_ids)

        for i, mid in enumerate(selected_model_ids):
            cfg = registry.get_config(mid)
            mname = cfg.name if cfg else mid
            status_text.markdown(f"⏳ Synthesizing with **{mname}**...")
            
            # Build per-model kwargs (IndicParler needs a 'description' param)
            synth_kwargs = dict(
                rate=rate_str,
                pitch=pitch_str,
                speaking_rate=speech_rate
            )
            if "indic_parler" in mid:
                synth_kwargs["description"] = indic_parler_description

            res = engine.synthesize_single(
                model_id=mid,
                text=input_text,
                session_id=st.session_state.session_id,
                **synth_kwargs
            )
            results[mid] = res
            progress_bar.progress(int(((i + 1) / total) * 100))

        status_text.markdown(f"🎉 **Synthesis Complete!** Successfully generated audio across {len(results)} models.")
        st.session_state.active_results = results
        st.session_state.last_prompt = input_text

    # Render Side-by-Side Results
    if st.session_state.active_results:
        st.markdown("---")
        st.markdown("### 🎧 Side-by-Side Comparison Grid")

        # Render each model's card
        card_cols = st.columns(min(len(st.session_state.active_results), 2))
        for idx, (mid, res) in enumerate(st.session_state.active_results.items()):
            col_target = card_cols[idx % len(card_cols)]
            with col_target:
                cfg = registry.get_config(mid)
                render_result_card(res, cfg, db, card_index=idx)

        st.markdown("#### 📋 Performance Summary Table")
        render_comparison_table(st.session_state.active_results)

# ==============================================================================
# TAB 2: BENCHMARK & EVALUATION LEADERBOARD
# ==============================================================================
with tab2:
    st.markdown("### 📊 Objective & Subjective Evaluation Leaderboard")
    st.caption("Aggregated latency, real-time factor, cost, and human subjective ratings from all historical runs.")

    leaderboard_df = db.get_leaderboard()
    
    if leaderboard_df.empty:
        st.info("No successful runs logged yet. Generate audio in the Studio tab to populate the leaderboard.")
    else:
        # Top KPI Metrics
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            total_runs = int(leaderboard_df["total_runs"].sum())
            st.metric("Total Runs Tested", f"{total_runs}")
        with kpi2:
            fastest_model = leaderboard_df.sort_values("avg_latency_sec").iloc[0]["model_name"]
            st.metric("Fastest Model", fastest_model)
        with kpi3:
            rated_df = leaderboard_df.dropna(subset=["avg_user_score"])
            top_rated = rated_df.sort_values("avg_user_score", ascending=False).iloc[0]["model_name"] if not rated_df.empty else "N/A"
            st.metric("Highest Rated", top_rated)
        with kpi4:
            avg_rtf = leaderboard_df["avg_rtf"].mean()
            st.metric("Average RTF", f"{avg_rtf:.2f}x")

        st.markdown("#### 🏆 Overall Leaderboard Table")
        st.dataframe(
            leaderboard_df,
            use_container_width=True,
            column_config={
                "model_name": "Model Name",
                "model_type": "Type",
                "total_runs": "Runs",
                "avg_latency_sec": st.column_config.NumberColumn("Avg Latency (s)", format="%.3f"),
                "avg_rtf": st.column_config.NumberColumn("Avg RTF", format="%.2f"),
                "avg_user_score": st.column_config.NumberColumn("User Score (1-5)", format="%.2f ⭐"),
                "avg_naturalness": st.column_config.NumberColumn("Naturalness", format="%.2f"),
                "avg_pronunciation": st.column_config.NumberColumn("Pronunciation", format="%.2f"),
                "avg_intelligibility": st.column_config.NumberColumn("Intelligibility", format="%.2f"),
                "total_cost_usd": st.column_config.NumberColumn("Total Cost", format="$%.4f")
            }
        )

        # Comparative Charts
        st.markdown("#### 📈 Visual Performance Comparison")
        chart_c1, chart_c2 = st.columns(2)

        with chart_c1:
            latency_chart = alt.Chart(leaderboard_df).mark_bar(cornerRadius=6).encode(
                x=alt.X('avg_latency_sec:Q', title='Average Latency (Seconds, lower is better)'),
                y=alt.Y('model_name:N', sort='x', title='Model'),
                color=alt.Color('model_type:N', scale=alt.Scale(domain=['api', 'local'], range=['#38bdf8', '#34d399'])),
                tooltip=['model_name', 'avg_latency_sec', 'model_type']
            ).properties(title="Synthesis Latency by Model", height=280)
            st.altair_chart(latency_chart, use_container_width=True)

        with chart_c2:
            rtf_chart = alt.Chart(leaderboard_df).mark_bar(cornerRadius=6).encode(
                x=alt.X('avg_rtf:Q', title='Real-Time Factor (RTF, lower is faster)'),
                y=alt.Y('model_name:N', sort='x', title='Model'),
                color=alt.Color('model_type:N', scale=alt.Scale(domain=['api', 'local'], range=['#38bdf8', '#34d399'])),
                tooltip=['model_name', 'avg_rtf', 'model_type']
            ).properties(title="Real-Time Factor (RTF) by Model", height=280)
            st.altair_chart(rtf_chart, use_container_width=True)

# ==============================================================================
# TAB 3: RUN HISTORY & DATASET EXPORT
# ==============================================================================
with tab3:
    st.markdown("### 📜 Synthesis Run History & Audio Dataset")
    st.caption("Complete historical audit trail of all Bengali TTS generations with direct audio replay and CSV/JSON export.")

    history_df = db.get_dataframe()

    if history_df.empty:
        st.info("No history recorded yet.")
    else:
        # Search & Filter Controls
        col_f1, col_f2, col_f3 = st.columns([2, 1, 1])
        with col_f1:
            search_query = st.text_input("🔍 Search by Text Prompt", placeholder="Type keyword to filter runs...")
        with col_f2:
            filter_model = st.selectbox("Filter by Model", ["All"] + list(history_df["model_name"].unique()))
        with col_f3:
            filter_status = st.selectbox("Filter Status", ["All", "Success", "Error"])

        filtered_df = history_df.copy()
        if search_query:
            filtered_df = filtered_df[filtered_df["text_prompt"].str.contains(search_query, case=False, na=False)]
        if filter_model != "All":
            filtered_df = filtered_df[filtered_df["model_name"] == filter_model]
        if filter_status == "Success":
            filtered_df = filtered_df[filtered_df["status"] == "success"]
        elif filter_status == "Error":
            filtered_df = filtered_df[filtered_df["status"] == "error"]

        st.markdown(f"Showing **{len(filtered_df)}** of **{len(history_df)}** total runs.")

        # Data Table
        display_cols = [
            "datetime_str", "model_name", "model_type", "latency_seconds",
            "duration_seconds", "real_time_factor", "overall_score", "text_prompt"
        ]
        available_display_cols = [c for c in display_cols if c in filtered_df.columns]
        st.dataframe(filtered_df[available_display_cols], use_container_width=True)

        # Audio Replay for Recent Runs
        st.markdown("#### 🔊 Audio Replay from Cache")
        recent_runs = filtered_df.head(6).to_dict("records")
        replay_cols = st.columns(min(len(recent_runs), 3) if recent_runs else 1)

        for i, run in enumerate(recent_runs):
            col_target = replay_cols[i % len(replay_cols)]
            with col_target:
                st.markdown(f"**{run['model_name']}** (`{run['datetime_str']}`)")
                st.caption(f"Prompt: *{run['text_prompt'][:60]}...*" if len(run.get('text_prompt', '')) > 60 else f"Prompt: *{run.get('text_prompt', '')}*")
                
                audio_path = run.get("audio_file_path", "")
                if audio_path and os.path.exists(audio_path):
                    st.audio(audio_path)
                else:
                    st.caption("Audio cache file not available.")

        # Export Actions
        st.markdown("---")
        st.markdown("#### 💾 Export Benchmark Dataset")
        col_exp1, col_exp2, col_exp3 = st.columns([1, 1, 2])
        
        with col_exp1:
            csv_data = history_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export as CSV",
                data=csv_data,
                file_name=f"bengali_tts_benchmark_{int(pd.Timestamp.now().timestamp())}.csv",
                mime="text/csv"
            )

        with col_exp2:
            json_data = history_df.to_json(orient="records", force_ascii=False, indent=2).encode('utf-8')
            st.download_button(
                label="📥 Export as JSON",
                data=json_data,
                file_name=f"bengali_tts_benchmark_{int(pd.Timestamp.now().timestamp())}.json",
                mime="application/json"
            )

        with col_exp3:
            if st.button("🗑️ Clear Run History", help="Permanently delete all logged runs and ratings"):
                db.clear_all()
                st.success("Run history cleared.")
                st.rerun()

# ==============================================================================
# TAB 4: MODEL REGISTRY & SETTINGS
# ==============================================================================
with tab4:
    st.markdown("### ⚙️ Model Registry Configuration & Health")
    st.caption("Inspect connected model adapters, verify health/connectivity, or add custom models.")

    all_configs = registry.list_models(only_enabled=False)

    # Health check card
    st.markdown("#### 🏥 Model Health & Connectivity")
    health_rows = []
    for cfg in all_configs:
        adapter = registry.get_adapter(cfg.id)
        if adapter:
            is_ok, status_msg = adapter.check_availability()
        else:
            is_ok, status_msg = False, "Adapter class not found"
        
        health_rows.append({
            "Model ID": cfg.id,
            "Model Name": cfg.name,
            "Type": cfg.type.upper(),
            "Provider": cfg.provider,
            "Status": "🟢 Available" if is_ok else "🔴 Unavailable",
            "Details": status_msg
        })

    st.dataframe(pd.DataFrame(health_rows), use_container_width=True)

    # Add Custom Model Form
    st.markdown("---")
    st.markdown("#### ➕ Register Custom Local / API Model")
    with st.form(key="add_model_form"):
        mc1, mc2 = st.columns(2)
        with mc1:
            new_id = st.text_input("Model ID (Unique)", placeholder="e.g. custom_fastspeech_bn")
            new_name = st.text_input("Display Name", placeholder="e.g. Custom Bengali FastSpeech2")
            new_type = st.selectbox("Model Type", ["local", "api"])
            new_provider = st.text_input("Provider", value="custom")
        with mc2:
            new_adapter_cls = st.selectbox("Adapter Class", ["LocalCustomAdapter", "LocalMMSAdapter", "EdgeTTSAdapter", "CloudAPIAdapter", "MockTTSAdapter"])
            new_ckpt = st.text_input("Checkpoint Path / HF Repo", placeholder="e.g. facebook/mms-tts-ben or ./checkpoints/model.pt")
            new_sr = st.number_input("Sample Rate (Hz)", min_value=8000, max_value=48000, value=24000, step=1000)
            new_cost = st.number_input("Cost per 1M characters ($)", min_value=0.0, value=0.0, step=1.0)

        add_submitted = st.form_submit_button("💾 Save Model to Registry")
        if add_submitted:
            if not new_id or not new_name:
                st.error("Model ID and Display Name are required.")
            else:
                from src.core.base_adapter import ModelConfig
                new_model_config = ModelConfig(
                    id=new_id,
                    name=new_name,
                    type=new_type,
                    provider=new_provider,
                    adapter_class=new_adapter_cls,
                    enabled=True,
                    sample_rate=int(new_sr),
                    cost_per_million_chars=float(new_cost),
                    checkpoint_path=new_ckpt
                )
                registry.add_custom_model(new_model_config, save_to_disk=True)
                st.success(f"✅ Successfully registered model '{new_name}' ({new_id}) to models.yaml!")
                st.rerun()
