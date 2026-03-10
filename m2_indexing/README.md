# M2 — BM25 + Vector Indexing

## What you built
Two separate search indexes over your M1 chunks:
- **BM25 index** — lightning-fast keyword search (like a turbo Ctrl+F)
- **Vector index** — semantic search that understands meaning

And a side-by-side comparison tool that shows you exactly where each one wins and fails.

---

## File Structure
```
m2_indexing/
├── bm25_index.py     ← BM25 index: build, save, search
├── vector_index.py   ← Vector index: embed, save, search
├── compare.py        ← Side-by-side query comparison (DO THIS!)
└── run_pipeline.py   ← Builds both indexes

data/indexes/         ← created when you run the pipeline
├── bm25.pkl          ← serialized BM25 index
└── vector_index.pkl  ← embeddings + chunks
```

---

## How to Run

```bash
pip install rank-bm25 numpy openai
# (or: pip install rank-bm25 numpy sentence-transformers for local)

# Set API key if using OpenAI
export OPENAI_API_KEY=sk-...

# Build both indexes
python run_pipeline.py

# See them compete side by side
python compare.py
```

---

## Key Concepts

### BM25 — How it scores

```
Score = Σ IDF(term) × TF(term, doc) × (k1 + 1) / (TF + k1 × (1 - b + b × |doc|/avgdl))
```

Don't panic — in plain English:
- **IDF**: Rare words matter more than common ones ("the" = useless, "coroutine" = very useful)
- **TF**: More occurrences = higher score, but with diminishing returns
- **Length norm**: Long chunks don't win just because they're longer

### Embeddings — What the numbers mean

Each chunk becomes a vector like:
```
"json.dumps converts to string" → [0.23, -0.11, 0.87, 0.02, ..., 0.44]  (1536 numbers)
"serialize object to JSON"      → [0.21, -0.09, 0.85, 0.04, ..., 0.41]  (very similar!)
```

Cosine similarity between these two = ~0.95 (very close in meaning space)

### Why you need BOTH

| Query type | BM25 | Vector |
|---|---|---|
| `json.dumps separators` | ✅ exact match | ✅ also finds it |
| `convert object to text format` | ❌ wrong words | ✅ finds json.dumps |
| `StopIteration` | ✅ rare exact term | ✅ also finds it |
| `handle errors gracefully` | ❌ generic words | ✅ finds exceptions |

---

## Experiments to Try

### Experiment A: Observe IDF in action
```python
from bm25_index import load_bm25_index
bm25, chunks, _ = load_bm25_index()

# High IDF = rare, important word
# Low IDF = common, ignored word
import sorted
top_rare   = sorted(bm25.idf.items(), key=lambda x: x[1], reverse=True)[:10]
top_common = sorted(bm25.idf.items(), key=lambda x: x[1])[:10]
print("Rarest words:", top_rare)
print("Most common:", top_common)
```

### Experiment B: Visualize the embedding space
```python
# Install: pip install matplotlib scikit-learn
from vector_index import VectorIndex
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

index = VectorIndex().load()
pca = PCA(n_components=2)
coords = pca.fit_transform(index.embeddings[:200])
plt.scatter(coords[:, 0], coords[:, 1], alpha=0.5)
plt.title("First 200 chunks in 2D embedding space")
plt.savefig("embedding_space.png")
```

---

## What's Next: M3 — Hybrid Retrieval (RRF)

We'll combine BM25 + Vector results using **Reciprocal Rank Fusion**:
- Run both searches
- Merge the ranked lists mathematically
- Get better results than either alone — every time

This is the core of what makes production RAG systems work.