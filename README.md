# AskMyDoc

A production-grade Retrieval-Augmented Generation (RAG) system built from scratch. Ask questions about any document corpus and get cited, grounded answers — no hallucinations.

---

## What it does

Upload PDFs, Word docs, Markdown, or plain text files. Ask questions in plain English. Get answers with clickable citations that link directly to the source.

```
You:  "How do I run an async function from synchronous Python?"

Bot:  "Use asyncio.run() to execute a coroutine from synchronous code.
       It creates a new event loop, runs the coroutine until completion,
       then closes the loop. [1]"

[1]  asyncio — asyncio.run  ↗ docs.python.org
```

Out-of-scope questions return a clear "not found" response instead of a hallucinated answer.

---

## Architecture

```
Documents (PDF / DOCX / MD / TXT / HTML)
         │
         ▼
M1  ─── Ingestion & Chunking
         400 tokens, 80 overlap, metadata preserved
         │
         ▼
M2  ─── Dual Indexing
         BM25 (keyword)  +  Vector (sentence-transformers, local, free)
         │
         ▼
M3  ─── Hybrid Retrieval
         Reciprocal Rank Fusion — merges both indexes by rank
         │
         ▼
M4  ─── Cross-Encoder Reranking
         ms-marco-MiniLM — precision pass over top candidates
         │
         ▼
M5  ─── Cited Generation
         LLM answers only from retrieved chunks, citations enforced
         │
         ▼
M6  ─── RAGAS Evaluation
         Faithfulness / Answer Relevancy / Context Recall
         CI gate blocks deployment if quality drops
         │
         ▼
UI  ─── Streamlit Chat Interface
         Clickable citations, pipeline sidebar, file upload, export
```

---

## Project structure

```
AskMyDoc/
├── m1_ingest/
│   ├── downloader.py          fetch HTML from any URL
│   ├── parser.py              extract sections + metadata
│   ├── chunker.py             recursive split (400 tokens, 80 overlap)
│   ├── universal_loader.py    PDF / DOCX / MD / TXT / HTML loader
│   ├── ingest.py              full pipeline + folder watcher
│   └── run_pipeline.py        original M1 runner
│
├── m2_indexing/
│   ├── bm25_index.py          BM25Okapi index builder
│   ├── vector_index.py        sentence-transformers embeddings
│   └── run_pipeline.py
│
├── m3_retrieval/
│   ├── hybrid_retriever.py    RRF fusion (BM25 + Vector)
│   └── ablation.py            retrieval comparison tests
│
├── m4_reranking/
│   ├── reranker.py            cross-encoder reranker + full RAG pipeline
│   └── ablation.py            Precision@1 before/after reranking
│
├── m5_generation/
│   ├── generator.py           citation-enforced LLM generation
│   └── stress_test.py         hallucination / citation failure tests
│
├── m6_eval/
│   ├── evaluator.py           RAGAS metrics (faithfulness/relevancy/recall)
│   ├── ci_check.py            CI gate (exits 0 = pass, 1 = fail)
│   └── rag_eval.yml           GitHub Actions workflow
│
├── ui/
│   └── app.py                 Streamlit chat interface
│
├── data/
│   ├── chunks/chunks.jsonl    pre-built chunks (commit this)
│   └── indexes/               bm25.pkl + vector_index.pkl (commit this)
│
├── docs/                      drop your documents here to ingest
├── diagnose.py                debug path/index issues
├── requirements.txt
└── .streamlit/
    └── config.toml
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your documents

```bash
# Option A — use the built-in Python docs (already ingested)
# Nothing to do, indexes are pre-built in data/

# Option B — ingest your own files
mkdir docs
cp your_file.pdf docs/
python m1_ingest/ingest.py
```

### 3. Set your LLM provider

In `m5_generation/generator.py`:

```python
# Option A — Anthropic (recommended)
LLM_PROVIDER = "anthropic"
# export ANTHROPIC_API_KEY=sk-ant-...

# Option B — local Ollama
LLM_PROVIDER = "ollama"
# ollama pull gemma2:2b
```

### 4. Run

```bash
streamlit run ui/app.py
# opens at http://localhost:8501
```

---

## Ingestion

### Drop files and re-index

```bash
# Ingest everything in docs/
python m1_ingest/ingest.py

# Ingest a specific file
python m1_ingest/ingest.py path/to/file.pdf

# Watch docs/ and auto-reindex on changes
python m1_ingest/ingest.py --watch
```

### Supported formats

| Format | Loader | Split strategy |
|--------|--------|----------------|
| PDF    | PyMuPDF | Per page |
| DOCX   | python-docx | By heading styles |
| Markdown | built-in | By # headings |
| TXT    | built-in | Every ~800 chars |
| HTML   | BeautifulSoup | By `<section>` tags |

---

## Evaluation

```bash
# Run full eval suite (8 samples, ~5 min)
cd m6_eval
python evaluator.py

# Check CI thresholds
python ci_check.py

# What the scores mean:
# Faithfulness    >= 0.80  — answers are grounded in chunks (no hallucination)
# Answer Relevancy >= 0.70  — answers address the question
# Context Recall  >= 0.70  — retrieval finds the right chunks
```

---

## Deployment

Deploy free to [Streamlit Community Cloud](https://share.streamlit.io):

```bash
# 1. Push to GitHub (indexes must be committed)
git add .
git commit -m "initial commit"
git push origin main

# 2. Go to share.streamlit.io
#    New app → your repo → ui/app.py → Deploy

# 3. Add API key in app Settings → Secrets:
[anthropic]
ANTHROPIC_API_KEY = "sk-ant-your-key-here"
```

See `DEPLOY.md` for full instructions and troubleshooting.

---

## Configuration

### Chunking (m1_ingest/chunker.py)
```python
CHUNK_SIZE    = 400   # tokens per chunk
CHUNK_OVERLAP = 80    # overlap between chunks (20% of chunk size)
```

### Retrieval (m3_retrieval/hybrid_retriever.py)
```python
RRF_K       = 60    # smoothing constant for rank fusion
FETCH_K     = 20    # candidates fetched from each retriever
FINAL_TOP_K = 5     # results passed to reranker
```

### Reranker (m4_reranking/reranker.py)
```python
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_K   = 5
```

### Generator (m5_generation/generator.py)
```python
LLM_PROVIDER    = "anthropic"        # "anthropic" | "ollama" | "openai"
ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
OLLAMA_MODEL    = "gemma2:2b"
```

### Eval thresholds (m6_eval/evaluator.py)
```python
FAITHFULNESS_THRESHOLD     = 0.80
ANSWER_RELEVANCY_THRESHOLD = 0.70
CONTEXT_RECALL_THRESHOLD   = 0.70
```

---

## Debugging

Run the diagnostic script if something is broken:

```bash
python diagnose.py
```

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| BM25 index not found | Wrong path resolution | Check `_ROOT` in `bm25_index.py` |
| Module not found | Missing from `sys.path` | Check path setup in `app.py` |
| Faithfulness = 0 | LLM ignoring citation rules | Lower temperature, check prompt |
| Context recall = 0 | Retrieval finding wrong chunks | Increase `FETCH_K`, rebuild indexes |
| Timeout on generation | Ollama not running | `ollama serve` or switch to Anthropic |

---

## Tech stack

| Component | Library | Notes |
|-----------|---------|-------|
| Chunking | langchain-text-splitters | RecursiveCharacterTextSplitter |
| BM25 | rank-bm25 | BM25Okapi |
| Embeddings | sentence-transformers | all-MiniLM-L6-v2, free, local |
| Reranker | sentence-transformers | ms-marco-MiniLM-L-6-v2 |
| LLM | anthropic / ollama / openai | configurable |
| UI | streamlit | |
| PDF | pymupdf | |
| DOCX | python-docx | |

---

## License

MIT
