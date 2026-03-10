# Ask My Docs — Streamlit UI

## What you built
A production-grade chat interface for your RAG pipeline with:
- Dark terminal-inspired aesthetic (JetBrains Mono + Crimson Pro)
- Chat history with full message threading
- Clickable citation cards → open source URL in new tab
- Live pipeline sidebar showing BM25 → Vector → RRF → Rerank → Generate
- Raw chunk inspector (toggle in sidebar)
- Session stats (query count, avg latency)
- Export conversation as Markdown
- Example query buttons when chat is empty
- NOT_FOUND banner for out-of-scope questions

---

## Setup

```bash
pip install streamlit

# Make sure you're in the ui/ directory
cd ui/

# Run the app
streamlit run app.py
```

Opens at: http://localhost:8501

---

## Project Structure Expected
```
AskMyDoc/
├── m1_ingest/
│   └── data/chunks/chunks.jsonl      ← must exist (run M1 first)
├── m2_indexing/
│   ├── data/indexes/bm25.pkl         ← must exist (run M2 first)
│   ├── data/indexes/vector_index.pkl ← must exist (run M2 first)
│   ├── bm25_index.py
│   └── vector_index.py
├── m3_retrieval/
│   └── hybrid_retriever.py
├── m4_reranking/
│   └── reranker.py
├── m5_generation/
│   └── generator.py
└── ui/
    └── app.py                        ← YOU ARE HERE
```

---

## UI Features Explained

### Citation Cards
Every source the LLM cited appears as a clickable card:
```
[1]  json  json.dumps — json encoder              ↗ docs.python.org
```
Click → opens the exact Python docs page in a new tab.

### Pipeline Sidebar
Shows each stage of the pipeline live as your query runs:
```
✓  BM25       keyword search
✓  Vector     semantic search
✓  RRF Fusion hybrid merge
→  Reranker   cross-encoder     ← currently running
·  Generator  cited answer
```

### Raw Chunks Toggle
Enable "Show raw chunks" in sidebar to see exactly which
chunks were retrieved, their RRF scores, and rerank scores.
Great for debugging why an answer is wrong.

### NOT_FOUND Handling
If your question is out of scope (not in Python docs),
the UI shows a clear red banner instead of a hallucinated answer.

### Export
Click "Export conversation" to download the full chat as
a Markdown file with clickable citation links.

---

## Customisation

### Change the docs source
To answer questions about YOUR docs instead of Python:
1. Replace `START_PAGES` in `m1_ingest/downloader.py`
2. Or add a new loader that reads PDF/Confluence/Notion
3. Re-run M1 → M2 to rebuild indexes
4. The UI needs no changes — it's pipeline-agnostic

### Change the LLM
In `m5_generation/generator.py`:
```python
LLM_PROVIDER = "anthropic"   # or "openai" or "ollama"
```

### Adjust sidebar defaults
In `app.py`:
```python
fetch_k = st.slider("Candidates to fetch", 5, 30, 20)  # change default
top_k   = st.slider("Results after rerank", 1, 10, 5)
```