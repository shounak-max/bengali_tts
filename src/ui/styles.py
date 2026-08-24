"""
Custom CSS styles and themes for the Avatar Bengali TTS Streamlit application.
Delivers a rich, dark-mode Bengali literary aesthetic with glassmorphic cards and badges.
"""


def get_custom_css() -> str:
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;600&family=Hind+Siliguri:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&family=Noto+Sans+Bengali:wght@400;500;600;700&display=swap');

    /* Global Typography & Palette */
    :root {
        --bg-dark: #0f172a;
        --card-bg: rgba(30, 41, 59, 0.7);
        --card-border: rgba(255, 255, 255, 0.08);
        --accent-emerald: #10b981;
        --accent-cyan: #06b6d4;
        --accent-rose: #f43f5e;
        --accent-amber: #f59e0b;
        --accent-indigo: #6366f1;
        --text-primary: #f8fafc;
        --text-muted: #94a3b8;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', 'Noto Sans Bengali', 'Hind Siliguri', sans-serif;
    }

    /* Bengali script specific styling */
    .bengali-text {
        font-family: 'Hind Siliguri', 'Noto Sans Bengali', sans-serif;
        line-height: 1.7;
        font-size: 1.05rem;
    }

    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.85) 50%, rgba(16, 185, 129, 0.15) 100%);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
    }

    .hero-subtitle {
        color: var(--text-muted);
        font-size: 1.0rem;
        margin-bottom: 0;
    }

    /* Model Result Card */
    .model-card {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid var(--card-border);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(10px);
        transition: all 0.2s ease-in-out;
    }

    .model-card:hover {
        border-color: rgba(56, 189, 248, 0.4);
        box-shadow: 0 8px 20px -4px rgba(0, 0, 0, 0.4);
        transform: translateY(-2px);
    }

    /* Badges */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .badge-local {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }

    .badge-api {
        background: rgba(6, 182, 212, 0.2);
        color: #38bdf8;
        border: 1px solid rgba(6, 182, 212, 0.4);
    }

    .badge-cloud {
        background: rgba(99, 102, 241, 0.2);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.4);
    }

    .badge-free {
        background: rgba(34, 197, 94, 0.2);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.4);
    }

    /* Metric Chips */
    .metric-chip-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 12px 0;
    }

    .metric-chip {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.82rem;
        color: #cbd5e1;
    }

    .metric-chip strong {
        color: #38bdf8;
        font-family: 'Fira Code', monospace;
    }

    /* Model Status Indicator */
    .status-success {
        color: #34d399;
        font-weight: 600;
    }
    .status-error {
        color: #f87171;
        font-weight: 600;
    }

    /* Streamlit widget tweaks */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: #ffffff;
        font-weight: 600;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 8px 20px;
        transition: all 0.2s ease;
    }

    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%);
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.4);
        border-color: rgba(255, 255, 255, 0.2);
    }

    /* Audio player wrapper */
    audio {
        width: 100%;
        height: 38px;
        border-radius: 20px;
        margin-top: 6px;
    }
    </style>
    """
