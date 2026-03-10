# M1 — Document Ingestion & Smart Chunking

## What you built
A production-grade ingestion pipeline that:
- Downloads real Python 3.x documentation
- Parses HTML into structured sections with metadata
- Chunks text intelligently using recursive splitting with overlap
- Outputs a `chunks.jsonl` file ready for indexing in M2

---

## File Structure
```
m1_ingest/
├── downloader.py     ← Step 1: Fetches HTML from docs.python.org
├── parser.py         ← Step 2: Extracts clean text + metadata from HTML
├── chunker.py        ← Step 3: Splits sections into retrieval-ready chunks
└── run_pipeline.py   ← Runs all 3 steps in order

data/                 ← created when you run the pipeline
├── raw_html/         ← downloaded .html files
├── parsed/
│   └── sections.jsonl
└── chunks/
    └── chunks.jsonl  ← INPUT for M2
```

---

## How to Run
```bash
# Install dependencies
pip install requests beautifulsoup4 tiktoken langchain-text-splitters tqdm

# Run the full pipeline
python run_pipeline.py

# Or run individual steps
python downloader.py
python parser.py
python chunker.py
```

---

## Key Concepts Learned

### 1. Why chunking matters
An LLM can't read a 500-page doc. We break it into chunks — the atomic
retrieval unit of any RAG system. The quality of your chunks directly 
determines the quality of your answers.

### 2. Chunking strategies (implemented in chunker.py)

| Strategy  | Split on              | Best for              |
|-----------|-----------------------|-----------------------|
| Fixed     | Every N tokens        | Speed, predictability |
| Recursive | Paragraphs→sentences  | Most text (our pick)  |
| Semantic  | Embedding similarity  | Topic-rich content    |

### 3. Overlap is context insurance
When we split "A B C D E" into chunks with overlap:
- Chunk 1: A B C D
- Chunk 2: C D E F    ← C D repeated from chunk 1

This ensures that if the answer spans a chunk boundary, at least
one chunk captures the full context.

### 4. Metadata = future citations
Every chunk stores:
- `url`           → shown as [1] citation in the final answer
- `module_name`   → lets you filter ("only search json docs")
- `section_title` → shown in the UI for transparency
- `chunk_id`      → unique ID for deduplication and tracking

---

## Experiments to Try

### Experiment A: Chunk size impact
```python
# In chunker.py, change:
CHUNK_SIZE = 200   # small: more chunks, more precise
CHUNK_SIZE = 800   # large: fewer chunks, more context
```
Observe: how does avg token count change? How many chunks are created?

### Experiment B: Compare strategies
```python
chunks_fixed     = chunk_sections(strategy="fixed")
chunks_recursive = chunk_sections(strategy="recursive")
# Print side by side: which preserves sentence boundaries better?
```

### Experiment C: Inspect a module
```python
json_chunks = [c for c in chunks if c.module_name == "json"]
for c in json_chunks:
    inspect_chunk(c)
```

---

## What's Next: M2 — BM25 + Vector Indexing

We'll take `data/chunks/chunks.jsonl` and:
1. Build a **BM25 index** (keyword search, like Ctrl+F)
2. Build a **Vector index** (semantic search, understand meaning)
3. Query both and compare results side by side

This is where the magic starts — you'll see why neither alone is enough.