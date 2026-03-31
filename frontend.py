"""
frontend.py  —  Streamlit UI for the Adaptive RAG pipeline
Run:  streamlit run frontend.py
"""

import streamlit as st
from backend import build_retriever, build_graph, run_query

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Adaptive RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Global CSS — Deep Navy + Amber/Blue Accent
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&family=Lato:wght@300;400;700&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'Lato', sans-serif;
        color: #c8d0e0 !important;
    }

    /* ── App background with subtle dot grid ── */
    .stApp {
        background-color: #080c14 !important;
        background-image: radial-gradient(rgba(99,179,237,0.07) 1px, transparent 1px);
        background-size: 28px 28px;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1424 0%, #090e1c 100%) !important;
        border-right: 1px solid rgba(99,179,237,0.1) !important;
    }
    [data-testid="stSidebar"] * { color: #8898aa !important; }
    [data-testid="stSidebar"] h3 {
        color: #c8d0e0 !important;
        font-family: 'Syne', sans-serif !important;
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.18em !important;
        text-transform: uppercase !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(99,179,237,0.08) !important;
    }

    /* ── Sidebar uploader ── */
    [data-testid="stFileUploadDropzone"] {
        background: rgba(99,179,237,0.04) !important;
        border: 1.5px dashed rgba(99,179,237,0.2) !important;
        border-radius: 10px !important;
        transition: border-color 0.2s, background 0.2s !important;
    }
    [data-testid="stFileUploadDropzone"]:hover {
        border-color: rgba(99,179,237,0.45) !important;
        background: rgba(99,179,237,0.07) !important;
    }

    /* ── Sidebar Build button (amber) ── */
    [data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, #f6ad55, #dd6b20) !important;
        color: #140800 !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.8rem !important;
        letter-spacing: 0.1em !important;
        box-shadow: 0 4px 18px rgba(246,173,85,0.28) !important;
        transition: all 0.2s !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        box-shadow: 0 6px 26px rgba(246,173,85,0.45) !important;
        transform: translateY(-1px) !important;
    }

    /* ── Ask button (blue) ── */
    [data-testid="column"]:last-child .stButton > button {
        background: linear-gradient(135deg, #63b3ed, #3182ce) !important;
        color: #03080f !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        height: 46px !important;
        box-shadow: 0 4px 18px rgba(99,179,237,0.28) !important;
        transition: all 0.2s !important;
    }
    [data-testid="column"]:last-child .stButton > button:hover {
        box-shadow: 0 6px 26px rgba(99,179,237,0.45) !important;
        transform: translateY(-1px) !important;
    }

    /* ── Text input ── */
    .stTextInput > div > div > input {
        background: rgba(8,12,20,0.9) !important;
        border: 1px solid rgba(99,179,237,0.18) !important;
        border-radius: 10px !important;
        padding: 0.75rem 1.1rem !important;
        font-size: 0.95rem !important;
        font-family: 'Lato', sans-serif !important;
        color: #e2e8f0 !important;
        height: 46px !important;
        transition: border-color 0.2s, box-shadow 0.2s !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: rgba(99,179,237,0.55) !important;
        box-shadow: 0 0 0 3px rgba(99,179,237,0.09) !important;
    }
    .stTextInput > div > div > input::placeholder { color: #2d3a50 !important; }

    /* ── Hero ── */
    .hero-wrap { padding: 2rem 0 1.8rem; }
    .hero-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        letter-spacing: 0.24em;
        color: #f6ad55;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .hero-eyebrow::before {
        content: '';
        display: inline-block;
        width: 24px; height: 1px;
        background: #f6ad55;
    }
    .hero-title {
        font-family: 'Syne', sans-serif;
        font-size: clamp(2.6rem, 5vw, 4.2rem);
        font-weight: 800;
        color: #eef2ff;
        line-height: 1.0;
        letter-spacing: -0.03em;
        margin: 0 0 0.45rem;
    }
    .hero-title .accent {
        background: linear-gradient(90deg, #63b3ed 30%, #f6ad55 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .hero-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #2d3a50;
        letter-spacing: 0.12em;
    }

    /* ── Entry question ── */
    .q-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.62rem;
        font-weight: 500;
        letter-spacing: 0.2em;
        color: #2d4a6e;
        text-transform: uppercase;
        margin-bottom: 0.18rem;
    }
    .q-text {
        font-family: 'Syne', sans-serif;
        font-size: 1.08rem;
        font-weight: 700;
        color: #dde4f0;
        margin-bottom: 0.55rem;
        line-height: 1.4;
    }

    /* ── Verdict badges ── */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 13px 4px 9px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.64rem;
        font-weight: 500;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .badge::before {
        content: '';
        width: 6px; height: 6px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .badge-CORRECT {
        background: rgba(72,187,120,0.1);
        color: #68d391;
        border: 1px solid rgba(72,187,120,0.28);
    }
    .badge-CORRECT::before { background: #68d391; box-shadow: 0 0 5px #68d391; }

    .badge-INCORRECT {
        background: rgba(245,101,101,0.1);
        color: #fc8181;
        border: 1px solid rgba(245,101,101,0.28);
    }
    .badge-INCORRECT::before { background: #fc8181; box-shadow: 0 0 5px #fc8181; }

    .badge-AMBIGUOUS {
        background: rgba(246,173,85,0.1);
        color: #f6ad55;
        border: 1px solid rgba(246,173,85,0.28);
    }
    .badge-AMBIGUOUS::before { background: #f6ad55; box-shadow: 0 0 5px #f6ad55; }

    /* ── Meta row chips ── */
    .meta-row {
        display: flex;
        gap: 7px;
        flex-wrap: wrap;
        align-items: center;
        margin: 0.4rem 0 1.1rem;
    }
    .meta-chip {
        background: rgba(99,179,237,0.05);
        border: 1px solid rgba(99,179,237,0.12);
        border-radius: 5px;
        padding: 3px 9px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.62rem;
        color: #3a5472;
        letter-spacing: 0.03em;
    }

    /* ── Answer card ── */
    .answer-card {
        background: rgba(10,15,26,0.92);
        border-radius: 14px;
        padding: 1.5rem 1.8rem;
        border: 1px solid rgba(99,179,237,0.1);
        font-size: 0.96rem;
        line-height: 1.82;
        color: #b0bcd4;
        position: relative;
        overflow: hidden;
    }
    /* Top accent bar per verdict */
    .answer-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
    }
    .answer-card-CORRECT::before  { background: linear-gradient(90deg, #48bb78, #9ae6b4); }
    .answer-card-INCORRECT::before { background: linear-gradient(90deg, #f56565, #feb2b2); }
    .answer-card-AMBIGUOUS::before { background: linear-gradient(90deg, #dd6b20, #f6ad55); }

    /* ── Divider between entries ── */
    .entry-divider {
        border: none;
        border-top: 1px solid rgba(99,179,237,0.06);
        margin: 2rem 0;
    }

    /* ── Expanders ── */
    .stExpander {
        background: rgba(8,12,20,0.6) !important;
        border: 1px solid rgba(99,179,237,0.09) !important;
        border-radius: 10px !important;
    }
    details summary p {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.72rem !important;
        color: #3a5472 !important;
    }

    /* ── Source pill ── */
    .source-pill {
        display: inline-block;
        background: rgba(99,179,237,0.07);
        border: 1px solid rgba(99,179,237,0.18);
        border-radius: 5px;
        padding: 2px 9px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.62rem;
        color: #4a7fa5;
        margin: 2px 4px 2px 0;
        max-width: 100%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    /* ── Alerts ── */
    .stAlert > div {
        background: rgba(10,15,26,0.8) !important;
        border: 1px solid rgba(99,179,237,0.15) !important;
        border-radius: 10px !important;
        color: #4a6280 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.8rem !important;
    }

    /* ── Spinner ── */
    .stSpinner > div { border-top-color: #63b3ed !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 4px; height: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(99,179,237,0.15); border-radius: 2px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(99,179,237,0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Sidebar — document upload
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📄 Knowledge Base")
    st.markdown(
        "<p style='font-size:0.74rem;color:#3a5068;line-height:1.65;margin-bottom:0.9rem;'>"
        "Upload one or more PDFs to index. "
        "They become the primary knowledge source.</p>",
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )

    build_btn = st.button("⚡ Build Index", use_container_width=True)

    st.divider()
    st.markdown("### ⚙️ Settings")
    show_context = st.toggle("Show refined context", value=False)
    show_web     = st.toggle("Show web sources",      value=True)

    st.divider()
    st.markdown(
        "<p style='font-size:0.63rem;color:#1e2d40;line-height:1.9;"
        "font-family:\"JetBrains Mono\",monospace;'>"
        "Adaptive RAG · LangGraph + Ollama<br>"
        "CORRECT &nbsp;→&nbsp; local docs<br>"
        "INCORRECT →&nbsp; web search<br>"
        "AMBIGUOUS →&nbsp; both"
        "</p>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
if "app"      not in st.session_state: st.session_state.app      = None
if "history"  not in st.session_state: st.session_state.history  = []
if "indexing" not in st.session_state: st.session_state.indexing = False

# ─────────────────────────────────────────────
# Index building
# ─────────────────────────────────────────────
if build_btn:
    if not uploaded_files:
        st.sidebar.error("Please upload at least one PDF first.")
    else:
        with st.sidebar:
            with st.spinner(f"Indexing {len(uploaded_files)} file(s)…"):
                retriever = build_retriever(uploaded_files)
                st.session_state.app = build_graph(retriever)
                st.session_state.history = []
        st.sidebar.success(f"✅ {len(uploaded_files)} PDF(s) indexed")

# ─────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-eyebrow">LangGraph · Ollama · FAISS</div>
        <div class="hero-title">Adaptive <span class="accent">RAG</span></div>
        <div class="hero-sub">local knowledge &nbsp;·&nbsp; web fallback &nbsp;·&nbsp; llm grading</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Query input ──
col_q, col_btn = st.columns([5, 1])
with col_q:
    question = st.text_input(
        "",
        placeholder="Ask anything about your documents…",
        label_visibility="collapsed",
    )
with col_btn:
    ask_btn = st.button("Ask →", use_container_width=True)

# ── Guard ──
if ask_btn and question:
    if st.session_state.app is None:
        st.warning("⚠️ Please upload PDFs and click **Build Index** first.")
    else:
        with st.spinner("Thinking…"):
            res = run_query(st.session_state.app, question)
        st.session_state.history.insert(0, {"q": question, "res": res})

# ─────────────────────────────────────────────
# Empty state
# ─────────────────────────────────────────────
if not st.session_state.history:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.session_state.app is None:
        st.info("👈 Upload PDFs in the sidebar and click **Build Index** to begin.")
    else:
        st.info("✅ Index ready — type a question above to get started.")

# ─────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────
for entry in st.session_state.history:
    q   = entry["q"]
    res = entry["res"]
    verdict     = res.get("verdict", "")
    reason      = res.get("reason",  "")
    web_q       = res.get("web_query", "")
    answer      = res.get("answer", "No answer generated.")
    web_docs    = res.get("web_docs", [])
    kept_strips = res.get("kept_strips", [])

    # Question
    st.markdown(
        f'<div class="q-label">Question</div>'
        f'<div class="q-text">{q}</div>',
        unsafe_allow_html=True,
    )

    # Badge + meta row
    meta_html = '<div class="meta-row">'
    meta_html += f'<span class="badge badge-{verdict}">{verdict}</span>'
    if reason:
        short = reason[:90] + ("…" if len(reason) > 90 else "")
        meta_html += f'<span class="meta-chip">{short}</span>'
    if web_q:
        meta_html += f'<span class="meta-chip">🔎 {web_q}</span>'
    meta_html += "</div>"
    st.markdown(meta_html, unsafe_allow_html=True)

    # Answer card with coloured top bar
    st.markdown(
        f'<div class="answer-card answer-card-{verdict}">{answer}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # Web sources expander
    if show_web and web_docs:
        with st.expander(f"🌐 Web sources ({len(web_docs)})"):
            for d in web_docs:
                url   = d.metadata.get("url", "")
                title = d.metadata.get("title", url or "Source")
                st.markdown(
                    f'<span class="source-pill">⬡ {title}</span>',
                    unsafe_allow_html=True,
                )
                if url:
                    st.markdown(f"[{url}]({url})", unsafe_allow_html=True)
                snippet = d.page_content[:300]
                st.caption(snippet + ("…" if len(d.page_content) > 300 else ""))
                st.divider()

    # Refined context expander
    if show_context and kept_strips:
        with st.expander(f"🔍 Refined context ({len(kept_strips)} sentences)"):
            for i, s in enumerate(kept_strips, 1):
                st.markdown(
                    f"<span style='font-family:JetBrains Mono,monospace;"
                    f"font-size:0.68rem;color:#2d4a6e;'>{i:02d}</span>"
                    f"&nbsp;&nbsp;<span style='color:#8898aa;font-size:0.88rem;'>{s}</span>",
                    unsafe_allow_html=True,
                )

    st.markdown('<hr class="entry-divider">', unsafe_allow_html=True)