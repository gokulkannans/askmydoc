# M5 — LLM Generation + Citation Enforcement

## What you built
A full RAG answer engine that retrieves, reranks, generates, and enforces
citations — with a stress test suite that exposes exactly where it breaks.

---

## File Structure
```
m5_generation/
├── generator.py     ← Full pipeline: retrieve → prompt → LLM → cited answer
├── stress_test.py   ← 5 failure modes, audits citation quality
└── README.md
```

---

## How to Run

### Option A — Ollama (free, local, recommended)
```bash
# 1. Install Ollama: https://ollama.ai
# 2. Pull a model
ollama pull llama3        # ~4GB, best quality
ollama pull mistral       # ~4GB, also great
ollama pull gemma2:2b     # ~1.5GB, fastest

# 3. Run
python generator.py
python stress_test.py
```

### Option B — Anthropic Claude (fast, cheap)
```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# In generator.py, change:
LLM_PROVIDER = "anthropic"

python generator.py
```

### Option C — OpenAI
```bash
pip install openai
export OPENAI_API_KEY=sk-...

# In generator.py, change:
LLM_PROVIDER = "openai"

python generator.py
```

---

## Key Concepts

### The citation enforcement prompt (the most important thing in M5)

```python
system_prompt = """You are a Python documentation assistant.

STRICT RULES:
1. Every factual claim MUST be followed by [N] citing the source.
2. ONLY use information from the provided chunks.
3. If the chunks don't contain enough info → respond "NOT_FOUND"
4. Be concise. No filler sentences.
"""
```

This prompt does four things:
- **Grounds** the LLM (no outside knowledge)
- **Forces citations** on every claim
- **Provides a safe exit** when it can't answer (NOT_FOUND)
- **Keeps it concise** (prevents padding that hides uncited claims)

### Why temperature = 0.1?

Higher temperature = more creative = more hallucination.
For factual RAG, you want the model to be *boring and accurate*.

```python
temperature = 0.1   # nearly deterministic, follows instructions strictly
temperature = 0.9   # creative, paraphrases, forgets citation rules
```

### The citation rate metric

```python
citation_rate = cited_sentences / total_sentences

# Good: 0.9+ (almost every claim cited)
# Ok:   0.7-0.9 (most claims cited, some openers uncited)
# Bad:  <0.7 (LLM is drifting into its own knowledge)
```

---

## The 5 Citation Failure Modes

| Failure | Symptom | Fix |
|---|---|---|
| Hallucination creep | Adds facts not in chunks | Stricter "FORBIDDEN" language in prompt |
| Citation drop | Claims without [N] | "Delete any sentence without a citation" |
| Wrong citation | [5] when only 3 chunks exist | Explicitly state N in prompt |
| Over-citation | [1][2][3] on simple facts | "Cite the single most relevant source" |
| NOT_FOUND bypass | Answers out-of-scope questions | Check retrieval quality first |

---

## Experiments

### Experiment A: Watch hallucination happen
```python
# In generator.py system_prompt, delete rule #2:
# "2. ONLY use information from the provided chunks."
# Then ask: "Compare json module to JavaScript's JSON.stringify"
# Watch the LLM confidently answer with outside knowledge.
```

### Experiment B: Temperature effect on citations
```python
# In call_ollama(), change:
"options": {"temperature": 0.9}   # vs 0.1
# Run the same query 3 times. Are citations consistent?
```

### Experiment C: Prompt length vs compliance
```python
# Try making the system prompt much longer with more rules.
# Does citation rate go up or down?
# (LLMs often ignore the middle of long prompts — "lost in the middle")
```

---

## What's Next: M6 — RAGAS Eval + CI Pipeline

M5 gives us a working system. M6 makes sure it STAYS working.

RAGAS is an LLM-based evaluation framework that scores:
- **Faithfulness**: Is every claim in the answer supported by a chunk?
- **Answer relevancy**: Does the answer actually address the question?
- **Context recall**: Did retrieval find the right chunks?

We hook this into a CI pipeline so that if a code change drops
faithfulness below 0.8, the pipeline blocks the deployment.