# M3 — Hybrid Retrieval with Reciprocal Rank Fusion

## What you built
A hybrid retriever that combines BM25 + Vector search using RRF,
and an ablation study that *proves* it beats either method alone.

---

## File Structure
```
m3_retrieval/
├── hybrid_retriever.py   ← Core: RRF fusion + HybridRetriever class
├── ablation.py           ← Proves hybrid > BM25 or Vector alone
└── README.md

(imports from m2_indexing — make sure M2 indexes are built first)
```

---

## How to Run
```bash
# Run hybrid search with debug output
python hybrid_retriever.py

# Run the ablation study (the important one)
python ablation.py
```

---

## Key Concepts

### Why RRF not score averaging?

```python
# ❌ Bad: scores are on different scales
merged_score = bm25_score + vector_score   # BM25=14.3, Vector=0.87 → apples + oranges

# ✅ Good: ranks are always comparable
rrf_score = 1/(bm25_rank + 60) + 1/(vector_rank + 60)  # always 0.0–0.033
```

### The k=60 constant visualized

```
Rank:    1      2      3      5      10     20     50
k=1:   0.500  0.333  0.250  0.167  0.091  0.048  0.019  ← rank 1 DOMINATES
k=60:  0.016  0.016  0.016  0.015  0.014  0.012  0.009  ← ranks spread evenly
k=200: 0.005  0.005  0.005  0.005  0.005  0.005  0.005  ← almost no difference
```

k=60 is the sweet spot: rank matters, but #1 isn't 50x better than #5.

### The `found_by` field tells you confidence

```
found_by = "BM25 + Vector"  → both systems agreed → highest confidence
found_by = "Vector"         → rescued by semantics, BM25 missed it
found_by = "BM25"           → exact keyword match, vector missed it
```

---

## Experiments

### Experiment A: Break RRF with extreme k values
```python
# In hybrid_retriever.py, change RRF_K and re-run ablation
RRF_K = 1    # rank #1 gets 0.5, rank #2 gets 0.33 — top rank dominates
RRF_K = 500  # almost no difference between rank 1 and rank 50
```

### Experiment B: What happens with FETCH_K = 3?
```python
FETCH_K = 3   # only merge top-3 from each → less noise but lower recall
FETCH_K = 50  # merge top-50 → higher recall but reranker works harder in M4
```

### Experiment C: Look at the overlap
After running `hybrid_retriever.py`, count how many results are:
- Found by both methods (high confidence)
- Found only by vector (semantic rescue)
- Found only by BM25 (keyword rescue)

The ratio tells you how "complementary" your two retrievers are.

---

## What's Next: M4 — Cross-Encoder Reranking

Right now we return the top-5 from RRF. But these 5 candidates are
ranked by a *combination* of keyword + semantic signals.

A cross-encoder does something much deeper: it reads the **query AND 
the chunk together** as a pair and scores their relevance directly.

It's slower (can't pre-compute, must run at query time) but far more
accurate — like the difference between a quick skim and careful reading.

M4 takes our top-5 hybrid results and reranks them to find the true #1.