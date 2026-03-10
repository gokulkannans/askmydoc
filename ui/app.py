"""
Ask My Docs — Streamlit UI
===========================
A production-grade chat interface for your RAG pipeline.

Features:
  - Chat history with message threading
  - Clickable citation cards that open source URLs
  - Live retrieval pipeline sidebar (shows BM25 → Vector → RRF → Rerank)
  - Source preview on hover
  - Export conversation as markdown

Run:
  pip install streamlit
  streamlit run app.py
"""

import sys
import time
from pathlib import Path

import streamlit as st

# ── Path setup ─────────────────────────────────────────────────────────────────
import sys, os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()  # AskMyDoc/
os.chdir(PROJECT_ROOT)  # so data/indexes/... relative paths resolve correctly

for mod in [
    "m1_ingest",
    "m2_indexing",
    "m3_retrieval",
    "m4_reranking",
    "m5_generation",
]:
    p = str(PROJECT_ROOT / mod)
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Ask My Docs",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Crimson+Pro:ital,wght@0,300;0,400;0,600;1,300;1,400&display=swap');

/* ── Base ── */
:root {
    --bg:        #0d0f12;
    --bg2:       #13161b;
    --bg3:       #1a1e25;
    --border:    #252a33;
    --accent:    #4af0a0;
    --accent2:   #f0a04a;
    --text:      #d4dae6;
    --text-muted:#6b7585;
    --danger:    #f04a4a;
}

html, body, [data-testid="stApp"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Crimson Pro', Georgia, serif;
    font-size: 17px;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.stDeployButton { display: none; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--bg2) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    margin-bottom: 12px !important;
    font-family: 'Crimson Pro', serif !important;
}
[data-testid="stChatMessage"] p {
    font-size: 17px !important;
    line-height: 1.7 !important;
    color: var(--text) !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
[data-testid="stChatInput"] textarea {
    font-family: 'Crimson Pro', serif !important;
    color: var(--text) !important;
    background: transparent !important;
}

/* ── Citation cards ── */
.citation-card {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--bg3);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 6px;
    padding: 10px 14px;
    margin: 6px 0;
    width: 100%;
    text-decoration: none;
    transition: border-color 0.2s, background 0.2s;
    cursor: pointer;
}
.citation-card:hover {
    border-color: var(--accent);
    background: #1f2930;
}
.citation-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    font-weight: 700;
    background: rgba(74,240,160,0.1);
    padding: 2px 7px;
    border-radius: 3px;
    white-space: nowrap;
}
.citation-module {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--accent2);
    white-space: nowrap;
}
.citation-title {
    font-size: 14px;
    color: var(--text);
    flex: 1;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.citation-url {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: var(--text-muted);
    white-space: nowrap;
}

/* ── Pipeline step badges ── */
.pipeline-step {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    margin: 4px 0;
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
}
.step-done   { border-left: 3px solid var(--accent); }
.step-active { border-left: 3px solid var(--accent2); animation: pulse 1s infinite; }
.step-wait   { border-left: 3px solid var(--border); color: var(--text-muted); }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.5; }
}

/* ── Header ── */
.app-header {
    display: flex;
    align-items: baseline;
    gap: 12px;
    padding: 20px 0 8px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 24px;
}
.app-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 20px;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -0.5px;
}
.app-sub {
    font-size: 14px;
    color: var(--text-muted);
}

/* ── Stat pills ── */
.stat-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    margin: 2px;
}
.pill-green  { background: rgba(74,240,160,0.1); color: var(--accent); border: 1px solid rgba(74,240,160,0.3); }
.pill-orange { background: rgba(240,160,74,0.1); color: var(--accent2); border: 1px solid rgba(240,160,74,0.3); }
.pill-red    { background: rgba(240,74,74,0.1);  color: var(--danger);  border: 1px solid rgba(240,74,74,0.3); }

/* ── NOT FOUND banner ── */
.not-found {
    background: rgba(240,74,74,0.07);
    border: 1px solid rgba(240,74,74,0.3);
    border-left: 3px solid var(--danger);
    border-radius: 6px;
    padding: 12px 16px;
    font-size: 15px;
    color: #f08080;
    margin: 8px 0;
}

/* ── Section labels ── */
.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 16px 0 8px 0;
}

/* ── Scrollbar ── */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Verify m1_ingest path is reachable ───────────────────────────────────────
_m1_path = PROJECT_ROOT / "m1_ingest"
if not _m1_path.exists():
    st.error(f"m1_ingest folder not found at: {_m1_path}")
    st.stop()

_loader_file = _m1_path / "universal_loader.py"
if not _loader_file.exists():
    st.error(f"universal_loader.py not found. Expected at: {_loader_file}")
    st.stop()

# Force-add to front of sys.path right before import
if str(_m1_path) not in sys.path:
    sys.path.insert(0, str(_m1_path))

from universal_loader import load_file  # noqa: E402
from ingest import run_ingest  # noqa: E402

# ── Pipeline loader (cached so it loads only once) ────────────────────────────


@st.cache_resource(show_spinner=False)
def load_pipeline():
    """Load the full RAG pipeline once and cache it."""
    from generator import CitedGenerator

    rag = CitedGenerator()
    rag.load()
    return rag


# ── Session state init ────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pipeline_stats" not in st.session_state:
    st.session_state.pipeline_stats = []
if "loading" not in st.session_state:
    st.session_state.loading = False
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "avg_latency" not in st.session_state:
    st.session_state.avg_latency = 0.0


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
    <div style='font-family:JetBrains Mono,monospace; font-size:18px; 
                color:#4af0a0; font-weight:700; padding: 16px 0 4px 0;'>
        ⬡ Ask My Docs
    </div>
    <div style='font-size:13px; color:#6b7585; margin-bottom:20px;'>
        Python Docs RAG System
    </div>
    """,
        unsafe_allow_html=True,
    )

    # ── Session stats ──────────────────────────────────────────────
    st.markdown(
        '<div class="section-label">Session Stats</div>', unsafe_allow_html=True
    )
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Queries", st.session_state.total_queries)
    with c2:
        st.metric("Avg latency", f"{st.session_state.avg_latency:.1f}s")

    st.divider()

    # ── Pipeline architecture ──────────────────────────────────────
    st.markdown(
        '<div class="section-label">Retrieval Pipeline</div>', unsafe_allow_html=True
    )

    steps = st.session_state.pipeline_stats or [
        ("⬡", "BM25", "keyword search", "wait"),
        ("⬡", "Vector", "semantic search", "wait"),
        ("⬡", "RRF Fusion", "hybrid merge", "wait"),
        ("⬡", "Reranker", "cross-encoder", "wait"),
        ("⬡", "Generator", "cited answer", "wait"),
    ]

    for icon, name, desc, status in steps:
        css_class = f"pipeline-step step-{status}"
        color = (
            "#4af0a0"
            if status == "done"
            else ("#f0a04a" if status == "active" else "#6b7585")
        )
        st.markdown(
            f"""
        <div class="{css_class}">
            <span style="color:{color}">{icon}</span>
            <div>
                <div style="color:{"#d4dae6" if status != "wait" else "#6b7585"}">{name}</div>
                <div style="font-size:10px; color:#6b7585">{desc}</div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Document Upload ────────────────────────────────────────────
    st.markdown(
        '<div class="section-label">Upload Documents</div>', unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        "Drop files to add to knowledge base",
        type=["pdf", "docx", "doc", "md", "txt", "html"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("⬆  Ingest & Reindex", use_container_width=True, type="primary"):
            import tempfile

            # Save uploads to a temp folder then ingest
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_paths = []
                for uf in uploaded_files:
                    dest = Path(tmpdir) / uf.name
                    dest.write_bytes(uf.read())
                    tmp_paths.append(dest)

                with st.spinner(
                    f"Ingesting {len(tmp_paths)} file(s) and rebuilding indexes..."
                ):
                    try:
                        run_ingest(tmp_paths, rebuild=True)
                        # Clear pipeline cache so new indexes are loaded
                        load_pipeline.clear()
                        st.session_state.messages = []
                        st.success(
                            f"✅ {len(tmp_paths)} file(s) ingested. Ask questions below!"
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

    st.divider()

    # ── Settings ───────────────────────────────────────────────────
    st.markdown('<div class="section-label">Settings</div>', unsafe_allow_html=True)
    fetch_k = st.slider("Candidates to fetch", 5, 30, 20)
    top_k = st.slider("Results after rerank", 1, 10, 5)
    show_raw = st.checkbox("Show raw chunks", value=False)

    st.divider()

    # ── Clear chat ─────────────────────────────────────────────────
    if st.button("⌫  Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pipeline_stats = []
        st.session_state.total_queries = 0
        st.session_state.avg_latency = 0.0
        st.rerun()

    # ── Export ────────────────────────────────────────────────────
    if st.session_state.messages:
        export_lines = []
        for m in st.session_state.messages:
            role = "**You**" if m["role"] == "user" else "**Assistant**"
            export_lines.append(f"{role}\n\n{m['content']}\n")
            if m.get("citations"):
                export_lines.append("**Sources:**")
                for c in m["citations"]:
                    export_lines.append(f"- [{c['number']}] [{c['title']}]({c['url']})")
            export_lines.append("---")

        st.download_button(
            "⬇  Export conversation",
            data="\n\n".join(export_lines),
            file_name="rag_conversation.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ── Main area ─────────────────────────────────────────────────────────────────

st.markdown(
    """
<div class="app-header">
    <span class="app-title">⬡ Ask My Docs</span>
    <span class="app-sub">Python Standard Library · Hybrid RAG · Cited Answers</span>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load pipeline ──────────────────────────────────────────────────────────────
with st.spinner("Initialising RAG pipeline..."):
    try:
        rag = load_pipeline()
        pipeline_ready = True
    except Exception as e:
        st.error(f"Failed to load pipeline: {e}")
        st.info("Make sure you've run M1–M4 pipelines first to build the indexes.")
        pipeline_ready = False
        st.stop()

# ── Render chat history ────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(
        msg["role"], avatar="user" if msg["role"] == "user" else "assistant"
    ):
        st.markdown(msg["content"])

        # Render citation cards for assistant messages
        if msg["role"] == "assistant" and msg.get("citations"):
            st.markdown(
                '<div class="section-label">Sources</div>', unsafe_allow_html=True
            )
            for c in msg["citations"]:
                st.markdown(
                    f"""
                <a href="{c["url"]}" target="_blank" class="citation-card">
                    <span class="citation-num">[{c["number"]}]</span>
                    <span class="citation-module">{c["module"]}</span>
                    <span class="citation-title">{c["title"]}</span>
                    <span class="citation-url">↗ docs.python.org</span>
                </a>
                """,
                    unsafe_allow_html=True,
                )

            # Timing pill
            if msg.get("latency"):
                st.markdown(
                    f"""
                <span class="stat-pill pill-green">⏱ {msg["latency"]:.2f}s</span>
                <span class="stat-pill pill-orange">📄 {msg.get("chunk_count", 0)} chunks</span>
                """,
                    unsafe_allow_html=True,
                )

        # Show raw chunks if enabled
        if msg["role"] == "assistant" and show_raw and msg.get("chunks"):
            with st.expander(f"Raw retrieved chunks ({len(msg['chunks'])})"):
                for i, chunk in enumerate(msg["chunks"], 1):
                    st.markdown(f"**[{i}] {chunk['module']} — {chunk['title']}**")
                    st.markdown(
                        f"*RRF: {chunk.get('rrf_score', 0):.4f} | Rerank: {chunk.get('rerank_score', 0):.2f}*"
                    )
                    st.code(chunk["text"][:400], language=None)
                    st.divider()


# ── Example queries (shown when chat is empty) ────────────────────────────────

if not st.session_state.messages:
    st.markdown('<div class="section-label">Try asking</div>', unsafe_allow_html=True)
    example_qs = [
        "How do I convert a Python dict to a JSON string?",
        "What's the difference between KeyError and IndexError?",
        "How do I create a directory including all parent folders?",
        "How do I iterate over two lists at the same time?",
        "How do I run an async function from synchronous code?",
    ]
    cols = st.columns(2)
    for i, q in enumerate(example_qs):
        with cols[i % 2]:
            if st.button(q, key=f"example_{i}", use_container_width=True):
                st.session_state._prefill = q
                st.rerun()


# ── Chat input ─────────────────────────────────────────────────────────────────

# Handle prefilled question from example buttons
prefill = st.session_state.pop("_prefill", "")
query = st.chat_input(
    "Ask anything about Python's standard library...", key="chat_input"
)
query = query or prefill

if query and pipeline_ready:
    # ── Add user message ───────────────────────────────────────────
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user", avatar="user"):
        st.markdown(query)

    # ── Stream pipeline steps in sidebar ──────────────────────────
    pipeline_steps = [
        ("🔍", "BM25", "keyword search", "done"),
        ("🧠", "Vector", "semantic search", "done"),
        ("⚡", "RRF Fusion", "hybrid merge", "done"),
        ("🎯", "Reranker", "cross-encoder", "active"),
        ("✨", "Generator", "cited answer", "wait"),
    ]

    # ── Generate answer ────────────────────────────────────────────
    with st.chat_message("assistant", avatar="assistant"):
        status_placeholder = st.empty()

        steps_display = [
            ("·", "BM25", "keyword search", "wait"),
            ("·", "Vector", "semantic search", "wait"),
            ("·", "RRF Fusion", "hybrid merge", "wait"),
            ("·", "Reranker", "cross-encoder", "wait"),
            ("·", "Generator", "cited answer", "wait"),
        ]

        def update_sidebar(active_idx):
            updated = []
            for i, (icon, name, desc, _) in enumerate(steps_display):
                if i < active_idx:
                    updated.append(("✓", name, desc, "done"))
                elif i == active_idx:
                    updated.append(("→", name, desc, "active"))
                else:
                    updated.append(("·", name, desc, "wait"))
            st.session_state.pipeline_stats = updated

        # Run pipeline with step-by-step sidebar updates
        t_start = time.time()

        update_sidebar(0)
        status_placeholder.markdown(
            '<div class="section-label">Searching with BM25 + Vector...</div>',
            unsafe_allow_html=True,
        )

        # Actual retrieval
        update_sidebar(3)
        status_placeholder.markdown(
            '<div class="section-label">Reranking candidates...</div>',
            unsafe_allow_html=True,
        )

        update_sidebar(4)
        status_placeholder.markdown(
            '<div class="section-label">Generating cited answer...</div>',
            unsafe_allow_html=True,
        )

        try:
            response = rag.answer(query)
        except Exception as e:
            response = None
            st.error(f"Pipeline error: {e}")

        t_elapsed = time.time() - t_start

        # Mark all done
        st.session_state.pipeline_stats = [
            ("✓", name, desc, "done") for (_, name, desc, _) in steps_display
        ]
        status_placeholder.empty()

        # ── Render response ────────────────────────────────────────
        if response is None:
            st.error("Something went wrong. Check your pipeline setup.")
            st.stop()

        elif not response.answered:
            st.markdown(
                """
            <div class="not-found">
                ⚠️ No relevant information found in the Python documentation for this query.
                Try rephrasing or asking about a specific Python standard library module.
            </div>
            """,
                unsafe_allow_html=True,
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "No relevant information found in the Python docs for this query.",
                    "citations": [],
                    "chunks": [],
                    "latency": t_elapsed,
                    "chunk_count": 0,
                }
            )

        else:
            # Render answer
            st.markdown(response.answer)

            # Build citation data for storage
            citations_data = [
                {
                    "number": c.number,
                    "title": c.title,
                    "url": c.url,
                    "module": c.module,
                }
                for c in response.citations
            ]

            # Render citation cards
            if citations_data:
                st.markdown(
                    '<div class="section-label">Sources</div>', unsafe_allow_html=True
                )
                for c in citations_data:
                    st.markdown(
                        f"""
                    <a href="{c["url"]}" target="_blank" class="citation-card">
                        <span class="citation-num">[{c["number"]}]</span>
                        <span class="citation-module">{c["module"]}</span>
                        <span class="citation-title">{c["title"]}</span>
                        <span class="citation-url">↗ docs.python.org</span>
                    </a>
                    """,
                        unsafe_allow_html=True,
                    )

            # Timing
            chunk_count = len(response.chunks)
            st.markdown(
                f"""
            <span class="stat-pill pill-green">⏱ {t_elapsed:.2f}s</span>
            <span class="stat-pill pill-orange">📄 {chunk_count} chunks retrieved</span>
            <span class="stat-pill {"pill-green" if response.answered else "pill-red"}">
                {"✓ answered" if response.answered else "✗ not found"}
            </span>
            """,
                unsafe_allow_html=True,
            )

            # Build chunk data for raw view
            chunks_data = [
                {
                    "module": c.module_name,
                    "title": c.section_title,
                    "text": c.text,
                    "url": c.url,
                    "rrf_score": c.rrf_score,
                    "rerank_score": c.rerank_score,
                }
                for c in response.chunks
            ]

            # Save to history
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "citations": citations_data,
                    "chunks": chunks_data,
                    "latency": t_elapsed,
                    "chunk_count": chunk_count,
                }
            )

            # Update session stats
            st.session_state.total_queries += 1
            n = st.session_state.total_queries
            prev_avg = st.session_state.avg_latency
            st.session_state.avg_latency = (prev_avg * (n - 1) + t_elapsed) / n

    st.rerun()
