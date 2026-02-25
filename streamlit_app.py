"""
Multimodal RAG Agent — Premium Interactive Dashboard

A stunning, professional Streamlit UI for uploading PDFs, asking questions,
seeing cited answers with source provenance, and viewing RAGAS evaluation scores.
Connects to the FastAPI backend running on port 8000.
"""

import time
import json
import httpx
import streamlit as st
import plotly.graph_objects as go
from streamlit_lottie import st_lottie

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
API_BASE = "http://localhost:8000"
REQUEST_TIMEOUT = 120

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Agent | Document Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Premium CSS Theme
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* ═══════ Google Fonts ═══════ */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    /* ═══════ Main Container ═══════ */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 25%, #1e2a4a 50%, #162032 75%, #0f0c29 100%);
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: rgba(15, 12, 41, 0.8);
        backdrop-filter: blur(12px);
    }

    /* ═══════ Sidebar ═══════ */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0b1f 0%, #151330 50%, #0d1b2a 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.12);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdown"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] span,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] li {
        color: #cbd5e1;
    }

    /* ═══════ Animations ═══════ */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(24px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    @keyframes pulse-glow {
        0%, 100% { box-shadow: 0 0 5px rgba(34, 197, 94, 0.4); }
        50% { box-shadow: 0 0 20px rgba(34, 197, 94, 0.8), 0 0 40px rgba(34, 197, 94, 0.3); }
    }
    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes typing-dot {
        0%, 60%, 100% { opacity: 0.3; transform: scale(0.8); }
        30% { opacity: 1; transform: scale(1.2); }
    }
    @keyframes countUp {
        from { opacity: 0; transform: scale(0.5); }
        to { opacity: 1; transform: scale(1); }
    }
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }
    @keyframes glow-border {
        0% { border-color: rgba(99, 102, 241, 0.3); }
        50% { border-color: rgba(6, 182, 212, 0.5); }
        100% { border-color: rgba(99, 102, 241, 0.3); }
    }

    .animate-fade-in-up {
        animation: fadeInUp 0.6s ease-out forwards;
    }
    .animate-fade-in {
        animation: fadeIn 0.5s ease-out forwards;
    }
    .stagger-1 { animation-delay: 0.1s; }
    .stagger-2 { animation-delay: 0.2s; }
    .stagger-3 { animation-delay: 0.3s; }

    /* ═══════ Glassmorphism Cards ═══════ */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .glass-card:hover {
        background: rgba(255, 255, 255, 0.07);
        border-color: rgba(99, 102, 241, 0.3);
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.12);
    }

    /* ═══════ Gradient Border Card ═══════ */
    .gradient-border-card {
        position: relative;
        background: rgba(15, 12, 41, 0.85);
        border-radius: 16px;
        padding: 1.5rem;
        overflow: hidden;
        z-index: 1;
    }
    .gradient-border-card::before {
        content: '';
        position: absolute;
        top: -2px; left: -2px; right: -2px; bottom: -2px;
        background: linear-gradient(135deg, #6366f1, #06b6d4, #8b5cf6, #6366f1);
        background-size: 300% 300%;
        border-radius: 18px;
        z-index: -1;
        animation: gradient-shift 4s ease infinite;
    }
    .gradient-border-card::after {
        content: '';
        position: absolute;
        top: 2px; left: 2px; right: 2px; bottom: 2px;
        background: rgba(15, 12, 41, 0.95);
        border-radius: 14px;
        z-index: -1;
    }

    /* ═══════ Metric Cards ═══════ */
    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.35s ease;
        animation: fadeInUp 0.5s ease-out forwards;
    }
    .metric-card:hover {
        border-color: rgba(99, 102, 241, 0.4);
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.1);
    }
    .metric-value {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: countUp 0.8s ease-out forwards;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 8px;
        font-weight: 500;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    /* ═══════ Score Colors ═══════ */
    .score-excellent {
        background: linear-gradient(135deg, #22c55e, #4ade80) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
    }
    .score-good {
        background: linear-gradient(135deg, #f59e0b, #fbbf24) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
    }
    .score-poor {
        background: linear-gradient(135deg, #ef4444, #f87171) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
    }

    /* ═══════ Source Badges ═══════ */
    .source-badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        transition: all 0.2s ease;
    }
    .badge-text {
        background: rgba(59, 130, 246, 0.12);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.25);
    }
    .badge-text:hover { box-shadow: 0 0 16px rgba(59, 130, 246, 0.3); }
    .badge-table {
        background: rgba(34, 197, 94, 0.12);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.25);
    }
    .badge-table:hover { box-shadow: 0 0 16px rgba(34, 197, 94, 0.3); }
    .badge-image {
        background: rgba(168, 85, 247, 0.12);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.25);
    }
    .badge-image:hover { box-shadow: 0 0 16px rgba(168, 85, 247, 0.3); }

    /* ═══════ Health Indicator ═══════ */
    .health-status {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }
    .health-online {
        background: rgba(34, 197, 94, 0.08);
        border: 1px solid rgba(34, 197, 94, 0.2);
    }
    .health-offline {
        background: rgba(239, 68, 68, 0.08);
        border: 1px solid rgba(239, 68, 68, 0.2);
    }
    .health-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .health-dot-online {
        background: #22c55e;
        animation: pulse-glow 2s ease-in-out infinite;
    }
    .health-dot-offline {
        background: #ef4444;
        box-shadow: 0 0 8px rgba(239, 68, 68, 0.5);
    }

    /* ═══════ Typing Indicator ═══════ */
    .typing-indicator {
        display: flex;
        gap: 5px;
        padding: 14px 20px;
        align-items: center;
    }
    .typing-indicator span.dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #6366f1;
        display: inline-block;
    }
    .typing-indicator span.dot:nth-child(1) { animation: typing-dot 1.4s infinite; }
    .typing-indicator span.dot:nth-child(2) { animation: typing-dot 1.4s infinite 0.2s; }
    .typing-indicator span.dot:nth-child(3) { animation: typing-dot 1.4s infinite 0.4s; }

    /* ═══════ Source Card ═══════ */
    .source-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.8rem;
        transition: all 0.25s ease;
    }
    .source-card:hover {
        background: rgba(255, 255, 255, 0.06);
        transform: translateX(4px);
    }
    .source-card-text { border-left: 3px solid rgba(59, 130, 246, 0.5); border: 1px solid rgba(59, 130, 246, 0.12); border-left: 3px solid rgba(59, 130, 246, 0.5); }
    .source-card-table { border-left: 3px solid rgba(34, 197, 94, 0.5); border: 1px solid rgba(34, 197, 94, 0.12); border-left: 3px solid rgba(34, 197, 94, 0.5); }
    .source-card-image { border-left: 3px solid rgba(168, 85, 247, 0.5); border: 1px solid rgba(168, 85, 247, 0.12); border-left: 3px solid rgba(168, 85, 247, 0.5); }

    .source-content {
        font-size: 0.8rem;
        color: #94a3b8;
        line-height: 1.7;
        white-space: pre-wrap;
        max-height: 140px;
        overflow-y: auto;
        margin-top: 8px;
        padding: 8px 12px;
        background: rgba(0, 0, 0, 0.15);
        border-radius: 8px;
        font-family: 'JetBrains Mono', 'Fira Code', monospace;
    }

    /* ═══════ Document Cards ═══════ */
    .doc-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1rem 1rem 1rem 1.2rem;
        margin-bottom: 0.8rem;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    .doc-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 4px;
        height: 100%;
        background: linear-gradient(180deg, #6366f1, #06b6d4);
        border-radius: 4px 0 0 4px;
    }
    .doc-card:hover {
        transform: translateX(4px);
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.08);
    }

    /* ═══════ Feature Cards ═══════ */
    .feature-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 2rem 1.5rem;
        text-align: center;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        min-height: 180px;
    }
    .feature-card:hover {
        background: rgba(255, 255, 255, 0.08);
        border-color: rgba(99, 102, 241, 0.35);
        transform: translateY(-6px);
        box-shadow: 0 20px 60px rgba(99, 102, 241, 0.15);
    }
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 0.8rem;
        display: inline-block;
        animation: float 3s ease-in-out infinite;
    }

    /* ═══════ Suggestion Pills ═══════ */
    .suggestion-container {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        justify-content: center;
        margin-top: 1rem;
    }

    /* ═══════ Custom Tab Styling ═══════ */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 14px;
        padding: 5px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 24px;
        border-radius: 10px;
        color: #94a3b8;
        font-weight: 500;
        font-size: 0.9rem;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: rgba(99, 102, 241, 0.15) !important;
        color: #a5b4fc !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: transparent !important;
    }
    .stTabs [data-baseweb="tab-border"] {
        display: none;
    }

    /* ═══════ Chat Styling ═══════ */
    [data-testid="stChatMessage"] {
        border-radius: 16px !important;
        margin-bottom: 1rem !important;
        padding: 1rem 1.2rem !important;
        animation: fadeInUp 0.4s ease-out;
    }

    [data-testid="stChatInput"] textarea {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(99, 102, 241, 0.2) !important;
        border-radius: 14px !important;
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: rgba(99, 102, 241, 0.5) !important;
        box-shadow: 0 0 24px rgba(99, 102, 241, 0.12) !important;
    }

    /* ═══════ Button Styling ═══════ */
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.3px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3) !important;
        color: white !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.45) !important;
    }
    .stButton > button[kind="secondary"],
    .stButton > button[data-testid="stBaseButton-secondary"] {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button[kind="secondary"]:hover,
    .stButton > button[data-testid="stBaseButton-secondary"]:hover {
        background: rgba(255, 255, 255, 0.1) !important;
        border-color: rgba(99, 102, 241, 0.3) !important;
    }

    /* ═══════ File Uploader ═══════ */
    [data-testid="stFileUploader"] {
        border-radius: 14px !important;
    }
    [data-testid="stFileUploader"] section {
        background: rgba(255, 255, 255, 0.02) !important;
        border: 2px dashed rgba(99, 102, 241, 0.2) !important;
        border-radius: 14px !important;
        padding: 1.2rem !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: rgba(99, 102, 241, 0.45) !important;
        background: rgba(99, 102, 241, 0.04) !important;
    }

    /* ═══════ Expander ═══════ */
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.06) !important;
        border-radius: 14px !important;
        overflow: hidden;
    }
    [data-testid="stExpander"] details summary {
        color: #e2e8f0 !important;
        font-weight: 500;
    }

    /* ═══════ Scrollbar ═══════ */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: rgba(255, 255, 255, 0.02); }
    ::-webkit-scrollbar-thumb { background: rgba(99, 102, 241, 0.25); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(99, 102, 241, 0.45); }

    /* ═══════ Dataframe ═══════ */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    /* ═══════ Slider ═══════ */
    [data-testid="stSlider"] [data-baseweb="slider"] div {
        color: #e2e8f0 !important;
    }

    /* ═══════ Divider ═══════ */
    [data-testid="stSidebar"] hr {
        border-color: rgba(99, 102, 241, 0.1) !important;
    }

    /* ═══════ Stat Cards Row ═══════ */
    .stat-row {
        display: flex;
        gap: 12px;
        margin: 0.5rem 0;
    }
    .stat-mini {
        flex: 1;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 8px 12px;
        text-align: center;
    }
    .stat-mini-value {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e2e8f0;
    }
    .stat-mini-label {
        font-size: 0.65rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Session State Init
# ──────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []
if "just_ingested" not in st.session_state:
    st.session_state.just_ingested = False


# ──────────────────────────────────────────────
# Lottie Animation Loader
# ──────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_lottie_url(url: str):
    """Fetch a Lottie animation JSON from a public URL."""
    try:
        r = httpx.get(url, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


# Lottie animation URLs
LOTTIE_URLS = {
    "hero": "https://lottie.host/4db68bbd-31f6-4cd8-84eb-189de081159f/IGmMCqhzpt.json",
    "upload": "https://lottie.host/1a2b3c4d-upload-anim/placeholder.json",
    "success": "https://lottie.host/cc29242e-1b50-4f1e-a95d-b9a9e91c9e8b/kXdFiFykOm.json",
    "empty": "https://lottie.host/4c46e8c8-03d7-4c47-a903-0fd0da49e16e/NIbMTCNWJa.json",
    "search": "https://lottie.host/e87f31ae-953e-4383-8c3c-a1a0e69a8079/w0cOyobQZ5.json",
}


# ──────────────────────────────────────────────
# API Helper Functions
# ──────────────────────────────────────────────
def check_health():
    """Check backend health status."""
    try:
        resp = httpx.get(f"{API_BASE}/health", timeout=5)
        return resp.json()
    except Exception:
        return None


def ingest_pdf(file_bytes: bytes, filename: str) -> dict:
    """Upload and ingest a PDF document."""
    resp = httpx.post(
        f"{API_BASE}/api/v1/ingest",
        files={"file": (filename, file_bytes, "application/pdf")},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def query_documents(question: str, top_k: int = 10, include_eval: bool = False) -> dict:
    """Send a question to the RAG pipeline."""
    resp = httpx.post(
        f"{API_BASE}/api/v1/query",
        json={
            "question": question,
            "top_k": top_k,
            "include_evaluation": include_eval,
        },
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def get_evaluation(query_id: str):
    """Fetch evaluation result for a query."""
    try:
        resp = httpx.get(f"{API_BASE}/api/v1/evaluations/{query_id}", timeout=10)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


def get_evaluation_summary():
    """Fetch aggregate evaluation metrics."""
    try:
        resp = httpx.get(f"{API_BASE}/api/v1/evaluations/summary", timeout=10)
        return resp.json()
    except Exception:
        return None


def poll_evaluation(query_id: str, max_wait: int = 30):
    """Poll for evaluation results until available or timeout."""
    for _ in range(max_wait // 2):
        result = get_evaluation(query_id)
        if result and result.get("faithfulness") is not None:
            return result
        time.sleep(2)
    return get_evaluation(query_id)


# ──────────────────────────────────────────────
# Rendering Helpers
# ──────────────────────────────────────────────
def render_source_badge(source_type: str) -> str:
    """Return HTML badge for source type."""
    badge_map = {
        "text": ("badge-text", "TEXT"),
        "table": ("badge-table", "TABLE"),
        "image": ("badge-image", "IMAGE"),
    }
    cls, label = badge_map.get(source_type, ("badge-text", "TEXT"))
    return f'<span class="source-badge {cls}">{label}</span>'


def get_score_class(value) -> str:
    """Get CSS class based on score value."""
    if value is None:
        return ""
    if value >= 0.8:
        return "score-excellent"
    elif value >= 0.5:
        return "score-good"
    return "score-poor"


def get_score_color(value) -> str:
    """Get hex color based on score value."""
    if value is None:
        return "#94a3b8"
    if value >= 0.8:
        return "#4ade80"
    elif value >= 0.5:
        return "#fbbf24"
    return "#f87171"


def render_metric_card(value, label: str) -> str:
    """Return HTML for a glass metric card."""
    if value is None:
        display = "—"
        score_cls = ""
    elif isinstance(value, float):
        display = f"{value:.2f}"
        score_cls = get_score_class(value)
    else:
        display = str(value)
        score_cls = ""

    return f"""
    <div class="metric-card">
        <div class="metric-value {score_cls}">{display}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def render_source_card(source: dict, index: int) -> str:
    """Render a glassmorphism source citation card."""
    source_type = source.get("source_type", "text")
    content = source.get("content", "")[:400]
    # Escape HTML in content
    content = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    page = source.get("page")
    score = source.get("score")

    card_cls = f"source-card-{source_type}"
    badge = render_source_badge(source_type)
    page_str = f'<span style="color: #64748b; font-size: 0.75rem; margin-left: 8px;">Page {page}</span>' if page else ""

    score_html = ""
    if score is not None:
        s_color = get_score_color(score)
        score_html = f'<span style="color: {s_color}; font-size: 0.72rem; font-weight: 600;">Score: {score:.3f}</span>'

    return f"""
    <div class="source-card {card_cls}">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>{badge} <strong style="color: #e2e8f0; font-size: 0.85rem;">Source {index}</strong>{page_str}</div>
            <div>{score_html}</div>
        </div>
        <div class="source-content">{content}</div>
    </div>
    """


def render_score_badge_inline(value, label: str) -> str:
    """Render inline score badge for chat."""
    if value is None:
        return ""
    color = get_score_color(value)
    rgb = {
        "#4ade80": "34, 197, 94",
        "#fbbf24": "251, 191, 36",
        "#f87171": "248, 113, 113",
        "#94a3b8": "148, 163, 184",
    }.get(color, "99, 102, 241")

    return f"""
    <div style="background: rgba({rgb}, 0.08); border: 1px solid rgba({rgb}, 0.2);
                border-radius: 12px; padding: 0.8rem 1rem; text-align: center;">
        <div style="font-size: 1.8rem; font-weight: 800; color: {color};
                    animation: countUp 0.8s ease-out;">{value:.2f}</div>
        <div style="font-size: 0.72rem; color: #94a3b8; margin-top: 4px;
                    font-weight: 500; letter-spacing: 0.5px; text-transform: uppercase;">{label}</div>
    </div>
    """


# ──────────────────────────────────────────────
# Plotly Chart Helpers
# ──────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#94a3b8"),
    hoverlabel=dict(
        bgcolor="rgba(15, 12, 41, 0.95)",
        font_color="#e2e8f0",
        bordercolor="rgba(99, 102, 241, 0.3)",
        font_size=12,
    ),
)


def create_gauge_chart(value, title: str):
    """Create a radial gauge chart for a score metric."""
    if value is None:
        value = 0

    if value >= 0.8:
        bar_color = "#22c55e"
    elif value >= 0.5:
        bar_color = "#f59e0b"
    else:
        bar_color = "#ef4444"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"font": {"size": 44, "color": "#e2e8f0", "family": "Inter"},
                "valueformat": ".2f"},
        title={"text": f"<b>{title}</b>",
               "font": {"size": 13, "color": "#94a3b8", "family": "Inter"}},
        gauge={
            "axis": {"range": [0, 1], "tickwidth": 0, "tickvals": [0, 0.5, 0.8, 1],
                     "ticktext": ["0", "0.5", "0.8", "1"],
                     "tickcolor": "rgba(255,255,255,0.1)",
                     "tickfont": {"color": "#475569", "size": 10}},
            "bar": {"color": bar_color, "thickness": 0.7},
            "bgcolor": "rgba(255,255,255,0.03)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 0.5], "color": "rgba(239, 68, 68, 0.04)"},
                {"range": [0.5, 0.8], "color": "rgba(245, 158, 11, 0.04)"},
                {"range": [0.8, 1], "color": "rgba(34, 197, 94, 0.04)"},
            ],
            "threshold": {
                "line": {"color": "#e2e8f0", "width": 2},
                "thickness": 0.8,
                "value": value,
            },
        },
    ))

    fig.update_layout(
        height=260,
        margin=dict(l=30, r=30, t=50, b=10),
        **PLOTLY_LAYOUT,
    )
    return fig


def create_eval_trend_chart(history: list):
    """Create a trend line chart from evaluation history."""
    x_labels = [f"Q{i+1}" for i in range(len(history))]
    faithfulness = [h.get("Faithfulness") or 0 for h in history]
    relevancy = [h.get("Relevancy") or 0 for h in history]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x_labels, y=faithfulness, name="Faithfulness",
        mode="lines+markers",
        line=dict(color="#6366f1", width=3, shape="spline"),
        marker=dict(size=10, color="#6366f1", line=dict(color="#a5b4fc", width=2)),
        fill="tozeroy",
        fillcolor="rgba(99, 102, 241, 0.06)",
        hovertemplate="<b>%{x}</b><br>Faithfulness: %{y:.2f}<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=x_labels, y=relevancy, name="Relevancy",
        mode="lines+markers",
        line=dict(color="#06b6d4", width=3, shape="spline"),
        marker=dict(size=10, color="#06b6d4", line=dict(color="#67e8f9", width=2)),
        fill="tozeroy",
        fillcolor="rgba(6, 182, 212, 0.06)",
        hovertemplate="<b>%{x}</b><br>Relevancy: %{y:.2f}<extra></extra>",
    ))

    fig.add_hline(y=0.8, line=dict(color="rgba(34, 197, 94, 0.25)", width=1, dash="dash"),
                  annotation_text="Good", annotation_font_color="#4ade80",
                  annotation_font_size=10)

    fig.update_layout(
        height=320,
        margin=dict(l=40, r=20, t=20, b=40),
        xaxis=dict(gridcolor="rgba(255,255,255,0.04)", color="#94a3b8",
                   tickfont=dict(size=11)),
        yaxis=dict(gridcolor="rgba(255,255,255,0.04)", range=[0, 1.05],
                   color="#94a3b8", tickfont=dict(size=11)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(color="#94a3b8", size=12)),
        hovermode="x unified",
        **PLOTLY_LAYOUT,
    )
    return fig


def create_chunk_bar_chart(doc: dict):
    """Create a horizontal stacked bar chart showing chunk distribution."""
    text_c = doc.get("text_chunks", 0)
    table_c = doc.get("table_chunks", 0)
    image_c = doc.get("image_chunks", 0)

    fig = go.Figure()
    if text_c > 0:
        fig.add_trace(go.Bar(
            y=[""], x=[text_c], name="Text", orientation="h",
            marker_color="rgba(59, 130, 246, 0.7)",
            text=[f"Text: {text_c}"], textposition="inside",
            textfont=dict(color="white", size=11, family="Inter"),
            hoverinfo="skip",
        ))
    if table_c > 0:
        fig.add_trace(go.Bar(
            y=[""], x=[table_c], name="Tables", orientation="h",
            marker_color="rgba(34, 197, 94, 0.7)",
            text=[f"Tables: {table_c}"], textposition="inside",
            textfont=dict(color="white", size=11, family="Inter"),
            hoverinfo="skip",
        ))
    if image_c > 0:
        fig.add_trace(go.Bar(
            y=[""], x=[image_c], name="Images", orientation="h",
            marker_color="rgba(168, 85, 247, 0.7)",
            text=[f"Images: {image_c}"], textposition="inside",
            textfont=dict(color="white", size=11, family="Inter"),
            hoverinfo="skip",
        ))

    fig.update_layout(
        barmode="stack", height=55,
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        **PLOTLY_LAYOUT,
    )
    return fig


# ══════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════
with st.sidebar:
    # --- Brand Header ---
    st.markdown("""
    <div style="text-align: center; padding: 0.8rem 0 0.3rem 0;">
        <div style="font-size: 1.1rem; margin-bottom: 2px; letter-spacing: -0.5px;">
            <span style="font-size: 1.6rem;">🔮</span>
        </div>
        <div style="font-size: 1.5rem; font-weight: 800; letter-spacing: -0.5px;">
            <span style="background: linear-gradient(135deg, #6366f1, #06b6d4);
                         -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                         background-clip: text;">RAG</span><span style="color: #e2e8f0; font-weight: 300;"> Agent</span>
        </div>
        <div style="font-size: 0.68rem; color: #475569; letter-spacing: 2.5px;
                     text-transform: uppercase; font-weight: 600; margin-top: 2px;">
            Document Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # --- Health Status ---
    health = check_health()
    if health and health.get("status") == "ok":
        collections = health.get("collections", 0)
        st.markdown(f"""
        <div class="health-status health-online">
            <div class="health-dot health-dot-online"></div>
            <div>
                <div style="font-size: 0.82rem; font-weight: 600; color: #4ade80;">
                    System Online
                </div>
                <div style="font-size: 0.7rem; color: #64748b;">
                    {collections} collection{"s" if collections != 1 else ""} active
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="health-status health-offline">
            <div class="health-dot health-dot-offline"></div>
            <div>
                <div style="font-size: 0.82rem; font-weight: 600; color: #f87171;">
                    Backend Offline
                </div>
                <div style="font-size: 0.7rem; color: #94a3b8;">
                    Start FastAPI on port 8000
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.code("uvicorn app.main:app --host 0.0.0.0 --port 8000", language="bash")
        st.stop()

    st.divider()

    # --- Upload Section ---
    st.markdown("""
    <div style="font-size: 0.82rem; font-weight: 600; color: #e2e8f0;
                margin-bottom: 0.5rem; letter-spacing: 0.3px;">
        <span style="margin-right: 6px;">📄</span> Upload Document
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF to extract text, tables, and images for querying.",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        file_size = len(uploaded_file.getvalue())
        st.markdown(f"""
        <div class="glass-card" style="padding: 0.7rem 1rem; margin: 0.5rem 0;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.5rem;">📎</span>
                <div>
                    <div style="font-size: 0.82rem; font-weight: 600; color: #e2e8f0;
                                white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
                                max-width: 160px;">
                        {uploaded_file.name}
                    </div>
                    <div style="font-size: 0.7rem; color: #64748b;">
                        {file_size / 1024:.1f} KB
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Ingest Document", use_container_width=True, type="primary", icon="🚀"):
            with st.spinner("Processing document..."):
                try:
                    result = ingest_pdf(uploaded_file.getvalue(), uploaded_file.name)
                    st.session_state.ingested_docs.append(result)
                    st.session_state.just_ingested = True
                    st.rerun()
                except httpx.HTTPStatusError as e:
                    st.error(f"Ingestion failed: {e.response.json().get('detail', str(e))}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

    # Success animation after ingestion
    if st.session_state.just_ingested:
        lottie_success = load_lottie_url(LOTTIE_URLS["success"])
        if lottie_success:
            st_lottie(lottie_success, height=80, key="success_anim", loop=False)
        st.markdown("""
        <div style="text-align: center; color: #4ade80; font-size: 0.82rem; font-weight: 600;">
            Document ingested successfully!
        </div>
        """, unsafe_allow_html=True)
        st.session_state.just_ingested = False

    st.divider()

    # --- Ingested Documents ---
    if st.session_state.ingested_docs:
        st.markdown("""
        <div style="font-size: 0.82rem; font-weight: 600; color: #e2e8f0;
                    margin-bottom: 0.5rem; letter-spacing: 0.3px;">
            <span style="margin-right: 6px;">📁</span> Ingested Documents
        </div>
        """, unsafe_allow_html=True)

        for idx, doc in enumerate(st.session_state.ingested_docs):
            total_chunks = (doc.get("text_chunks", 0)
                          + doc.get("table_chunks", 0)
                          + doc.get("image_chunks", 0))
            st.markdown(f"""
            <div class="doc-card animate-fade-in-up">
                <div style="font-weight: 600; font-size: 0.82rem; color: #e2e8f0;
                            margin-bottom: 8px; padding-left: 8px;
                            white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                    {doc.get("filename", "Unknown")}
                </div>
                <div style="display: flex; gap: 6px; padding-left: 8px; flex-wrap: wrap;">
                    <span class="source-badge badge-text">{doc.get("text_chunks", 0)} text</span>
                    <span class="source-badge badge-table">{doc.get("table_chunks", 0)} tables</span>
                    <span class="source-badge badge-image">{doc.get("image_chunks", 0)} images</span>
                </div>
                <div style="font-size: 0.68rem; color: #475569; margin-top: 8px; padding-left: 8px;">
                    {doc.get("total_pages", 0)} pages &middot; {total_chunks} total chunks
                </div>
            </div>
            """, unsafe_allow_html=True)

    # --- Footer ---
    st.markdown("""
    <div style="position: fixed; bottom: 0; padding: 0.6rem 0; text-align: center; width: 100%;">
        <div style="font-size: 0.62rem; color: #334155; letter-spacing: 0.5px;">
            Powered by LangChain &middot; ChromaDB &middot; GPT-4o
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# MAIN AREA — TABS
# ══════════════════════════════════════════════════
tab_chat, tab_eval, tab_docs = st.tabs([
    "💬  Ask Questions",
    "📊  Evaluation Dashboard",
    "📁  Documents",
])


# ═══════════════════════════════════════════════
# TAB 1: ASK QUESTIONS
# ═══════════════════════════════════════════════
with tab_chat:

    # --- Query Settings Bar ---
    st.markdown("""
    <div style="margin-bottom: 0.5rem;">
        <span style="font-size: 0.78rem; color: #64748b; font-weight: 500;
                     letter-spacing: 0.5px; text-transform: uppercase;">Query Settings</span>
    </div>
    """, unsafe_allow_html=True)

    settings_col1, settings_col2 = st.columns([3, 1])
    with settings_col1:
        top_k = st.slider("Sources to retrieve", min_value=1, max_value=50, value=10, key="top_k")
    with settings_col2:
        include_eval = st.checkbox("RAGAS Eval", value=False, key="eval_checkbox",
                                   help="Run faithfulness & relevancy scoring on each answer")

    st.markdown("<div style='margin-bottom: 0.5rem;'></div>", unsafe_allow_html=True)

    # --- Hero Welcome (when no chat history) ---
    if not st.session_state.chat_history:
        # Lottie hero animation
        lottie_hero = load_lottie_url(LOTTIE_URLS["hero"])
        if lottie_hero:
            col_l, col_c, col_r = st.columns([1.2, 2, 1.2])
            with col_c:
                st_lottie(lottie_hero, height=200, key="hero_anim")

        # Welcome text
        st.markdown("""
        <div style="text-align: center; margin: 0.5rem 0 1.5rem 0;" class="animate-fade-in-up">
            <h1 style="font-size: 2.4rem; font-weight: 900; margin-bottom: 0.5rem; line-height: 1.2;
                       background: linear-gradient(135deg, #6366f1 0%, #06b6d4 40%, #8b5cf6 80%, #6366f1 100%);
                       background-size: 200% 200%;
                       animation: gradient-shift 5s ease infinite;
                       -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                       background-clip: text;">
                Document Intelligence Agent
            </h1>
            <p style="font-size: 1rem; color: #94a3b8; max-width: 520px; margin: 0 auto;
                      line-height: 1.6;">
                Upload PDFs and ask natural language questions. Get precise answers
                with source citations and quality evaluation scores.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Feature cards
        feat_cols = st.columns(3)
        features = [
            ("🔍", "Multimodal Search", "Text, tables & charts indexed in unified vector space", "stagger-1"),
            ("📊", "Quality Scoring", "RAGAS faithfulness & relevancy evaluation", "stagger-2"),
            ("📎", "Source Citations", "Every answer traced back to original sources", "stagger-3"),
        ]

        for col, (icon, title, desc, stagger) in zip(feat_cols, features):
            with col:
                st.markdown(f"""
                <div class="feature-card animate-fade-in-up {stagger}">
                    <div class="feature-icon">{icon}</div>
                    <div style="font-weight: 700; font-size: 0.95rem; color: #e2e8f0;
                                margin-bottom: 0.5rem;">{title}</div>
                    <div style="font-size: 0.8rem; color: #94a3b8; line-height: 1.5;">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

        # Quick suggestion pills
        st.markdown("""
        <div style="text-align: center; margin: 1.8rem 0 0.8rem 0;">
            <span style="font-size: 0.72rem; color: #475569; font-weight: 600;
                         letter-spacing: 2px; text-transform: uppercase;">Try Asking</span>
        </div>
        """, unsafe_allow_html=True)

        suggestions = [
            "What are the key financial highlights?",
            "Summarize the tables in this document",
            "What risks are mentioned?",
        ]

        pill_cols = st.columns(3)
        for col, suggestion in zip(pill_cols, suggestions):
            with col:
                if st.button(suggestion, key=f"pill_{suggestion}", use_container_width=True):
                    st.session_state["prefill_question"] = suggestion
                    st.rerun()

    # --- Chat History Display ---
    for entry in st.session_state.chat_history:
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(entry["question"])

        with st.chat_message("assistant", avatar="🔮"):
            st.markdown(entry["answer"])

            # Sources
            if entry.get("sources"):
                with st.expander(f"📎 {len(entry['sources'])} Sources Referenced", expanded=False):
                    for i, src in enumerate(entry["sources"], 1):
                        st.markdown(render_source_card(src, i), unsafe_allow_html=True)

            # Evaluation scores
            if entry.get("evaluation"):
                ev = entry["evaluation"]
                ev_cols = st.columns(2)
                with ev_cols[0]:
                    st.markdown(
                        render_score_badge_inline(ev.get("faithfulness"), "Faithfulness"),
                        unsafe_allow_html=True,
                    )
                with ev_cols[1]:
                    st.markdown(
                        render_score_badge_inline(ev.get("answer_relevancy"), "Answer Relevancy"),
                        unsafe_allow_html=True,
                    )

    # --- Chat Input ---
    question = st.chat_input("Ask a question about your documents...")

    # Handle suggestion pill clicks
    if not question and st.session_state.get("prefill_question"):
        question = st.session_state.pop("prefill_question")

    if question:
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🔮"):
            # Typing indicator
            typing_placeholder = st.empty()
            typing_placeholder.markdown("""
            <div class="typing-indicator">
                <span class="dot"></span>
                <span class="dot"></span>
                <span class="dot"></span>
                <span style="margin-left: 10px; font-size: 0.82rem; color: #64748b; font-weight: 500;">
                    Searching documents &amp; generating answer...
                </span>
            </div>
            """, unsafe_allow_html=True)

            try:
                result = query_documents(question, top_k=top_k, include_eval=include_eval)
                typing_placeholder.empty()

                answer = result.get("answer", "No answer generated.")
                sources = result.get("sources", [])
                query_id = result.get("query_id", "")

                st.markdown(answer)

                # Sources
                if sources:
                    with st.expander(f"📎 {len(sources)} Sources Referenced", expanded=True):
                        for i, src in enumerate(sources, 1):
                            st.markdown(render_source_card(src, i), unsafe_allow_html=True)

                # Evaluation
                evaluation = None
                if include_eval and query_id:
                    eval_placeholder = st.empty()
                    eval_placeholder.markdown("""
                    <div class="typing-indicator">
                        <span class="dot"></span>
                        <span class="dot"></span>
                        <span class="dot"></span>
                        <span style="margin-left: 10px; font-size: 0.82rem; color: #64748b;">
                            Running RAGAS evaluation...
                        </span>
                    </div>
                    """, unsafe_allow_html=True)

                    evaluation = poll_evaluation(query_id)
                    eval_placeholder.empty()

                    if evaluation:
                        ev_cols = st.columns(2)
                        with ev_cols[0]:
                            st.markdown(
                                render_score_badge_inline(
                                    evaluation.get("faithfulness"), "Faithfulness"),
                                unsafe_allow_html=True,
                            )
                        with ev_cols[1]:
                            st.markdown(
                                render_score_badge_inline(
                                    evaluation.get("answer_relevancy"), "Answer Relevancy"),
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info("Evaluation still processing. Check the Evaluation Dashboard tab later.")

                # Save to chat history and rerun to hide hero / show clean chat
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                    "query_id": query_id,
                    "evaluation": evaluation,
                })
                st.rerun()

            except httpx.HTTPStatusError as e:
                typing_placeholder.empty()
                detail = e.response.json().get("detail", str(e))
                st.error(f"Query failed: {detail}")
            except Exception as e:
                typing_placeholder.empty()
                st.error(f"Error: {str(e)}")


# ═══════════════════════════════════════════════
# TAB 2: EVALUATION DASHBOARD
# ═══════════════════════════════════════════════
with tab_eval:
    st.markdown("""
    <div class="animate-fade-in-up">
        <h2 style="font-size: 1.6rem; font-weight: 800; margin-bottom: 0.3rem;
                   background: linear-gradient(135deg, #6366f1, #06b6d4);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                   background-clip: text;">
            RAGAS Evaluation Metrics
        </h2>
        <p style="color: #64748b; font-size: 0.85rem; margin-bottom: 1rem;">
            Measuring faithfulness and relevancy of RAG-generated answers
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Refresh Metrics", key="refresh_eval", icon="🔄"):
        st.rerun()

    summary = get_evaluation_summary()

    if summary and summary.get("total_queries", 0) > 0:
        # --- Top Row: Total Queries + Gauge Charts ---
        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            total = summary.get("total_queries", 0)
            st.markdown(f"""
            <div class="gradient-border-card" style="text-align: center; min-height: 240px;
                        display: flex; flex-direction: column; justify-content: center;
                        align-items: center;">
                <div style="font-size: 4rem; font-weight: 900; line-height: 1;
                            background: linear-gradient(135deg, #6366f1, #06b6d4);
                            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                            background-clip: text;
                            animation: countUp 1s ease-out;">{total}</div>
                <div style="color: #94a3b8; font-size: 0.82rem; font-weight: 500;
                            margin-top: 10px; letter-spacing: 0.5px; text-transform: uppercase;">
                    Total Evaluated Queries
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            fig_faith = create_gauge_chart(
                summary.get("avg_faithfulness"), "Avg Faithfulness")
            st.plotly_chart(fig_faith, use_container_width=True,
                          config={"displayModeBar": False})

        with col3:
            fig_rel = create_gauge_chart(
                summary.get("avg_answer_relevancy"), "Avg Answer Relevancy")
            st.plotly_chart(fig_rel, use_container_width=True,
                          config={"displayModeBar": False})

        st.markdown("<div style='margin: 1rem 0;'></div>", unsafe_allow_html=True)

        # --- Evaluation History ---
        history_entries = []
        for entry in st.session_state.chat_history:
            if entry.get("evaluation"):
                ev = entry["evaluation"]
                history_entries.append({
                    "Question": entry["question"][:80] + ("..." if len(entry["question"]) > 80 else ""),
                    "Faithfulness": ev.get("faithfulness"),
                    "Relevancy": ev.get("answer_relevancy"),
                    "Query ID": entry.get("query_id", "")[:12] + "...",
                })

        # Trend chart (if >= 2 data points)
        if len(history_entries) >= 2:
            st.markdown("""
            <div style="margin-bottom: 0.5rem;">
                <span style="font-size: 0.78rem; color: #64748b; font-weight: 600;
                             letter-spacing: 1px; text-transform: uppercase;">Score Trends</span>
            </div>
            """, unsafe_allow_html=True)
            fig_trend = create_eval_trend_chart(history_entries)
            st.plotly_chart(fig_trend, use_container_width=True,
                          config={"displayModeBar": False})

        # History table
        if history_entries:
            st.markdown("""
            <div style="margin: 1rem 0 0.5rem 0;">
                <span style="font-size: 0.78rem; color: #64748b; font-weight: 600;
                             letter-spacing: 1px; text-transform: uppercase;">Query History</span>
            </div>
            """, unsafe_allow_html=True)
            st.dataframe(
                history_entries,
                use_container_width=True,
                column_config={
                    "Faithfulness": st.column_config.ProgressColumn(
                        min_value=0, max_value=1, format="%.2f",
                    ),
                    "Relevancy": st.column_config.ProgressColumn(
                        min_value=0, max_value=1, format="%.2f",
                    ),
                },
            )
        else:
            st.markdown("""
            <div style="text-align: center; color: #64748b; margin: 1rem 0; padding: 1rem;
                        background: rgba(255,255,255,0.02); border-radius: 12px;
                        border: 1px dashed rgba(255,255,255,0.08);">
                <p style="font-size: 0.85rem;">No evaluated queries in this session yet.</p>
                <p style="font-size: 0.78rem; color: #475569;">
                    Enable <strong>RAGAS Eval</strong> when asking questions to see history here.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Score Interpretation Guide
        with st.expander("📖 Score Interpretation Guide", expanded=False):
            st.markdown("""
            | Score Range | Faithfulness | Answer Relevancy |
            |:-----------:|:-------------|:-----------------|
            | **0.9 - 1.0** | All claims fully supported by context | Answer fully addresses the question |
            | **0.7 - 0.9** | Most claims well supported | Answer mostly relevant with minor gaps |
            | **0.5 - 0.7** | Some claims lack support | Answer partially addresses the question |
            | **< 0.5** | Significant hallucination detected | Answer misses the core question |
            """)

    else:
        # Empty state
        col_l, col_c, col_r = st.columns([1, 2, 1])
        with col_c:
            lottie_empty = load_lottie_url(LOTTIE_URLS["empty"])
            if lottie_empty:
                st_lottie(lottie_empty, height=220, key="eval_empty")

            st.markdown("""
            <div style="text-align: center; margin-top: 1rem;">
                <p style="color: #94a3b8; font-size: 1rem; font-weight: 500;">
                    No evaluations yet
                </p>
                <p style="color: #64748b; font-size: 0.85rem; line-height: 1.6;">
                    Enable the <strong>RAGAS Eval</strong> checkbox when asking questions
                    to see faithfulness and relevancy scores here.
                </p>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TAB 3: DOCUMENTS
# ═══════════════════════════════════════════════
with tab_docs:
    st.markdown("""
    <div class="animate-fade-in-up">
        <h2 style="font-size: 1.6rem; font-weight: 800; margin-bottom: 0.3rem;
                   background: linear-gradient(135deg, #6366f1, #06b6d4);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                   background-clip: text;">
            Document Library
        </h2>
        <p style="color: #64748b; font-size: 0.85rem; margin-bottom: 1rem;">
            Ingested documents and system status
        </p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.ingested_docs:
        col_l, col_c, col_r = st.columns([1, 2, 1])
        with col_c:
            lottie_docs = load_lottie_url(LOTTIE_URLS["search"])
            if lottie_docs:
                st_lottie(lottie_docs, height=200, key="docs_empty")

            st.markdown("""
            <div style="text-align: center; margin-top: 1rem;">
                <p style="color: #94a3b8; font-size: 1rem; font-weight: 500;">
                    No documents ingested yet
                </p>
                <p style="color: #64748b; font-size: 0.85rem;">
                    Upload a PDF in the sidebar to get started.
                </p>
            </div>
            """, unsafe_allow_html=True)
    else:
        for doc in st.session_state.ingested_docs:
            total_chunks = (doc.get("text_chunks", 0)
                          + doc.get("table_chunks", 0)
                          + doc.get("image_chunks", 0))

            st.markdown(f"""
            <div class="glass-card animate-fade-in-up" style="margin-bottom: 1rem;">
                <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                    <div>
                        <div style="font-weight: 700; font-size: 1.05rem; color: #e2e8f0;
                                    margin-bottom: 4px;">
                            <span style="margin-right: 8px;">📄</span>{doc.get("filename", "Unknown")}
                        </div>
                        <div style="font-size: 0.72rem; color: #475569;">
                            ID: {doc.get("doc_id", "")[:20]}...
                        </div>
                    </div>
                    <div style="background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(99, 102, 241, 0.2);
                                border-radius: 10px; padding: 6px 14px; text-align: center;">
                        <div style="font-size: 1.2rem; font-weight: 700; color: #a5b4fc;">
                            {doc.get("total_pages", 0)}
                        </div>
                        <div style="font-size: 0.65rem; color: #64748b; text-transform: uppercase;
                                    letter-spacing: 0.5px;">pages</div>
                    </div>
                </div>
                <div style="margin-top: 12px;">
                    <div class="stat-row">
                        <div class="stat-mini" style="border-color: rgba(59, 130, 246, 0.15);">
                            <div class="stat-mini-value" style="color: #60a5fa;">{doc.get("text_chunks", 0)}</div>
                            <div class="stat-mini-label">Text Chunks</div>
                        </div>
                        <div class="stat-mini" style="border-color: rgba(34, 197, 94, 0.15);">
                            <div class="stat-mini-value" style="color: #4ade80;">{doc.get("table_chunks", 0)}</div>
                            <div class="stat-mini-label">Table Chunks</div>
                        </div>
                        <div class="stat-mini" style="border-color: rgba(168, 85, 247, 0.15);">
                            <div class="stat-mini-value" style="color: #c084fc;">{doc.get("image_chunks", 0)}</div>
                            <div class="stat-mini-label">Image Chunks</div>
                        </div>
                        <div class="stat-mini" style="border-color: rgba(99, 102, 241, 0.15);">
                            <div class="stat-mini-value">{total_chunks}</div>
                            <div class="stat-mini-label">Total</div>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Chunk distribution bar
            fig = create_chunk_bar_chart(doc)
            st.plotly_chart(fig, use_container_width=True,
                          config={"displayModeBar": False})

    st.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)

    # --- System Status Cards ---
    st.markdown("""
    <div style="margin-bottom: 0.8rem;">
        <span style="font-size: 0.78rem; color: #64748b; font-weight: 600;
                     letter-spacing: 1px; text-transform: uppercase;">System Status</span>
    </div>
    """, unsafe_allow_html=True)

    health_data = check_health()
    if health_data:
        stat_cols = st.columns(3)
        with stat_cols[0]:
            status_str = health_data.get("chromadb", "unknown")
            status_display = "Connected" if status_str == "connected" else "Error"
            status_color = "#4ade80" if status_str == "connected" else "#f87171"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="-webkit-text-fill-color: {status_color};
                     background: none; color: {status_color}; font-size: 1.4rem;">
                    {status_display}
                </div>
                <div class="metric-label">ChromaDB</div>
            </div>
            """, unsafe_allow_html=True)
        with stat_cols[1]:
            st.markdown(
                render_metric_card(health_data.get("collections", 0), "Collections"),
                unsafe_allow_html=True,
            )
        with stat_cols[2]:
            st.markdown(
                render_metric_card(len(st.session_state.ingested_docs), "Session Documents"),
                unsafe_allow_html=True,
            )
    else:
        st.markdown("""
        <div style="text-align: center; color: #f87171; padding: 1rem;
                    background: rgba(239, 68, 68, 0.05); border-radius: 12px;
                    border: 1px solid rgba(239, 68, 68, 0.15);">
            Could not fetch system status from the backend.
        </div>
        """, unsafe_allow_html=True)
