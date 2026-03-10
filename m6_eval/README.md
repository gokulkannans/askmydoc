# M6 — RAGAS Evaluation + CI Pipeline

## What you built
An automated quality gate that scores your RAG system on three metrics
and blocks deployment if quality drops below your thresholds.

---

## File Structure
```
m6_eval/
├── evaluator.py      ← Runs all eval samples, scores 3 metrics, saves report
├── ci_check.py       ← Reads report, exits 0 (pass) or 1 (fail) for CI
├── rag_eval.yml      ← GitHub Actions workflow (copy to .github/workflows/)
└── README.md
```

---

## How to Run

```bash
# Run full evaluation (takes 5-10 min for 8 samples)
python evaluator.py

# Check CI thresholds against saved report
python ci_check.py

# Run both in sequence (what CI does)
python evaluator.py && python ci_check.py
```

---

## The Three Metrics Explained

### 1. Faithfulness (target: ≥ 0.80)
```
Measures: Does the answer hallucinate?

How: Break answer into claims → verify each against retrieved chunks
     faithfulness = verified_claims / total_claims

Score 1.0 = every claim is in the chunks       (perfect)
Score 0.5 = half the claims are hallucinated   (dangerous)
Score 0.0 = answer is entirely made up         (catastrophic)

When it drops: You changed the system prompt, or switched LLMs,
               or the LLM ignored the "only use chunks" rule.
Fix: Tighten system prompt. Lower temperature.
```

### 2. Answer Relevancy (target: ≥ 0.70)
```
Measures: Does the answer address the question?

How: Generate 3 questions from the answer → measure embedding similarity
     to original question
     relevancy = avg cosine_sim(generated_questions, original_question)

Score 1.0 = answer is directly on topic       (perfect)
Score 0.5 = answer drifts off topic           (concerning)
Score 0.0 = answer has nothing to do with Q   (broken)

When it drops: LLM is going off on tangents, or retrieval is
               finding unrelated chunks.
Fix: Check retrieval quality first (M3/M4). Then tighten prompt.
```

### 3. Context Recall (target: ≥ 0.70)
```
Measures: Did retrieval find what was needed to answer?

How: Break ground truth into sentences → check if each is in context
     recall = sentences_in_context / total_sentences

Score 1.0 = context contains everything needed  (perfect)
Score 0.5 = context is missing half the answer  (retrieval failing)
Score 0.0 = context is completely irrelevant    (retrieval broken)

When it drops: Chunk size changed, embedding model changed,
               FETCH_K too low, or docs weren't re-indexed.
Fix: Re-run M1 and M2. Check FETCH_K in M3.
```

---

## The CI Flow

```
Developer makes a change (e.g. tweaks chunk size in M1)
           ↓
Opens a Pull Request
           ↓
GitHub Actions triggers rag_eval.yml
           ↓
evaluator.py runs → saves eval_report.json
           ↓
ci_check.py reads report
           ↓
    All metrics ≥ threshold?
         ↙          ↘
       YES            NO
        ↓              ↓
    ✅ PASS         ❌ FAIL
    PR can merge    PR is blocked
```

---

## How to Add Your Own Eval Samples

```python
# In evaluator.py, add to EVAL_SAMPLES:
EvalSample(
    question     = "How do I sort a list in reverse order?",
    ground_truth = "Use list.sort(reverse=True) or sorted(list, reverse=True). "
                   "The sort() method modifies in place, sorted() returns a new list.",
    category     = "procedural"
),
```

Good eval sets have:
- 60% factual questions (specific API details)
- 30% procedural questions (how do I do X)
- 10% out-of-scope questions (tests NOT_FOUND behaviour)

Aim for 50-100 samples before going to production.

---

## Threshold Tuning

```python
# In evaluator.py — tune these based on your domain:
FAITHFULNESS_THRESHOLD     = 0.80   # raise for medical/legal (0.95+)
ANSWER_RELEVANCY_THRESHOLD = 0.70   # lower for exploratory Q&A
CONTEXT_RECALL_THRESHOLD   = 0.70   # raise if ground truth is precise
```

Medical/legal RAG: set faithfulness to 0.95 — hallucination is dangerous.
General enterprise RAG: 0.80 faithfulness is usually sufficient.

---

## 🎓 What You've Built — Full System Summary

```
User query
    │
    ▼
M1 ── Chunks (smart split, metadata, overlap)
    │
    ▼
M2 ── BM25 index + Vector index (local embeddings)
    │
    ▼
M3 ── Hybrid retrieval (RRF fusion)
    │
    ▼
M4 ── Cross-encoder reranking (Precision@1)
    │
    ▼
M5 ── Cited LLM answer (citation enforcement, NOT_FOUND fallback)
    │
    ▼
M6 ── RAGAS eval + CI gate (Faithfulness, Relevancy, Recall)
    │
    ▼
Trusted, cited, grounded answer ✅
```

This is the exact architecture used in production RAG systems
at companies like Notion, Intercom, Klarna, and Anthropic.
You've built all of it from scratch.