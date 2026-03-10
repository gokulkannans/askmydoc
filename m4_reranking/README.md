# M4 — Cross-Encoder Reranking

## What you built
A cross-encoder reranker that takes the top-20 candidates from hybrid
retrieval and deeply scores each (query, chunk) pair to find the true #1.

Combined with M3, this forms the complete `RAGRetriever` class used in M5.

---

## File Structure
```
m4_reranking/
├── reranker.py     ← CrossEncoderReranker + RAGRetriever (full pipeline)
├── ablation.py     ← Proves reranking improves Precision@1
└── README.md
```

---

## How to Run
```bash
pip install sentence-transformers   # already installed from M2

# See the full pipeline with before/after rank comparison
python reranker.py

# Measure Precision@1 improvement from reranking
python ablation.py
```

---

## Key Concepts

### Bi-encoder vs Cross-encoder

```
Bi-encoder (M2):
  embed(query)  →  [0.23, 0.87, ...]
  embed(chunk)  →  [0.21, 0.85, ...]
  score = cosine_similarity(q_vec, c_vec)

  ✅ Fast: chunk embeddings pre-computed
  ❌ Query and chunk never "see" each other

Cross-encoder (M4):
  score = transformer([query] [SEP] [chunk])

  ✅ Deep: query and chunk interact through every layer
  ❌ Slow: must run at query time, can't pre-compute
```

### Why the two-stage design

```
Stage 1 — Hybrid retrieval (M3)
  Goal: RECALL — make sure the right chunk is in top-20
  Speed: ~25ms (pre-computed indexes)
  
Stage 2 — Cross-encoder (M4)  
  Goal: PRECISION — make sure right chunk is #1
  Speed: ~300ms (20 forward passes through transformer)
  Input: only the 20 candidates from Stage 1
  
Total: ~325ms — fast enough for real-time user queries
```

### The rank_delta field

When you run `reranker.py`, watch for chunks with big rank deltas:

```
↑7  means: hybrid ranked it #8, reranker moved it to #1
↓4  means: hybrid ranked it #2, reranker pushed it to #6
```

Large upward jumps are the reranker's superpower — rescuing good chunks
that BM25/vector buried because of surface-level keyword mismatch.

---

## Experiments

### Experiment A: Vary FETCH_K
```python
# In reranker.py
FETCH_K = 5    # fewer candidates → faster but lower recall ceiling
FETCH_K = 50   # more candidates → higher recall but slower reranking

# Question: at what FETCH_K does Precision@1 stop improving?
# That's your optimal operating point.
```

### Experiment B: Try a stronger reranker model
```python
# In reranker.py, change:
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"   # 12-layer, slower, better
RERANKER_MODEL = "cross-encoder/ms-marco-electra-base"      # even stronger
```

### Experiment C: Observe the score distribution
```python
# After reranking, print ALL scores (not just top-5)
scores = reranker.model.predict([(query, c.text) for c in candidates])
print(sorted(scores, reverse=True))
# Notice: often one score is much higher than the rest
# That's the cross-encoder being confident. Good sign.
```

---

## What's Next: M5 — LLM Generation + Citation Enforcement

We now have a reliable top-K retrieval pipeline. M5 passes these chunks
to an LLM with a carefully engineered prompt that:

1. Forces the LLM to only use information from the retrieved chunks
2. Requires every claim to be cited as [1], [2], etc.
3. Refuses to answer if no relevant chunk was found (no hallucination)
4. Returns structured output so citations are machine-readable