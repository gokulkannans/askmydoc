"""
M2 - Step 1: BM25 Index
=========================
BM25 = Best Match 25. The gold standard keyword search algorithm.
Used by Elasticsearch, Lucene, and most search engines under the hood.

🧠 HOW BM25 WORKS (simple version):

  Score(query, chunk) depends on THREE things:

  1. TERM FREQUENCY (TF): How often does the query word appear in this chunk?
     More occurrences = higher score. BUT it's diminishing returns —
     going from 1→2 occurrences helps a lot, 10→11 barely matters.

  2. INVERSE DOCUMENT FREQUENCY (IDF): How rare is this word across ALL chunks?
     "the", "is", "a" appear everywhere → low IDF → almost ignored
     "serialization", "coroutine" appear rarely → high IDF → very important

  3. DOCUMENT LENGTH NORMALIZATION: Long chunks get slightly penalized
     so they don't win just because they contain more words.

Real-world analogy:
  Imagine 1000 people each holding a flashcard. You shout "JSON serialize!"
  Each person scores themselves: "Do I have those words? How rare are they?
  Am I a reasonable length?" Top scorers raise their hand. That's BM25.
"""

import json
import pickle
import re
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

# pip install rank-bm25
from rank_bm25 import BM25Okapi

# ── Absolute paths (work regardless of where script is run from) ──────────────
_HERE = Path(__file__).parent.resolve()  # m2_indexing/
_ROOT = _HERE.parent  # AskMyDoc/
CHUNKS_PATH = _ROOT / "data" / "chunks" / "chunks.jsonl"
INDEX_DIR = _ROOT / "data" / "indexes"


# ── Text Preprocessing ────────────────────────────────────────────────────────


def tokenize(text: str) -> List[str]:
    """
    Convert text to a list of lowercase tokens.

    This is critical — BM25 is EXACT MATCH at the token level.
    "JSON" and "json" should match, so we lowercase everything.
    We also split on punctuation so "json.dumps" → ["json", "dumps"]
    which means a query for "json" still finds it.
    """
    text = text.lower()
    tokens = re.findall(r"\b[a-z0-9_]+\b", text)  # alphanumeric + underscore
    return tokens


# ── Build BM25 Index ─────────────────────────────────────────────────────────


def build_bm25_index(chunks_path: Path = CHUNKS_PATH):
    """
    Load all chunks and build a BM25 index.

    Returns:
      bm25     - the index object (for querying)
      chunks   - original chunk dicts (for retrieving text/metadata)
      corpus   - tokenized texts (for inspection/debugging)
    """
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("📖 Loading chunks...")
    chunks = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line.strip()))

    print(f"  Loaded {len(chunks)} chunks\n")

    print("🔤 Tokenizing corpus for BM25...")
    corpus = [tokenize(c["text"]) for c in chunks]

    print("🏗️  Building BM25 index (this is instant for <100k chunks)...")
    bm25 = BM25Okapi(corpus)

    # Save everything to disk so we don't rebuild every run
    index_path = INDEX_DIR / "bm25.pkl"
    with open(index_path, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks, "corpus": corpus}, f)

    print(f"✅ BM25 index saved → {index_path}")
    print(f"   Vocabulary size : {len(bm25.idf)} unique terms")
    print(f"   Corpus size     : {len(corpus)} documents")

    return bm25, chunks, corpus


# ── Query BM25 ────────────────────────────────────────────────────────────────


def load_bm25_index():
    """Load pre-built index from disk."""
    index_path = INDEX_DIR / "bm25.pkl"
    if not index_path.exists():
        raise FileNotFoundError("BM25 index not found. Run build_bm25_index() first.")
    with open(index_path, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["chunks"], data["corpus"]


def bm25_search(query: str, top_k: int = 5, bm25=None, chunks=None) -> List[dict]:
    """
    Search the BM25 index for a query string.
    Returns top_k chunks with their BM25 scores.
    """
    if bm25 is None:
        bm25, chunks, _ = load_bm25_index()

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    # Get indices of top-k scores
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
        :top_k
    ]

    results = []
    for idx in top_indices:
        result = dict(chunks[idx])  # copy chunk metadata
        result["bm25_score"] = float(scores[idx])
        result["retrieval_method"] = "bm25"
        results.append(result)

    return results


# ── Interactive Demo ──────────────────────────────────────────────────────────


def print_results(query: str, results: List[dict]):
    print(f"\n{'═' * 60}")
    print(f'  Query: "{query}"')
    print(f"{'═' * 60}")
    for i, r in enumerate(results, 1):
        print(f"\n  [{i}] Score: {r['bm25_score']:.3f}")
        print(f"      Module  : {r['module_name']} → {r['section_title'][:55]}")
        print(f"      URL     : {r['url']}")
        print(f"      Preview : {r['text'][:180]}...")
    print()


if __name__ == "__main__":
    # Build the index
    bm25, chunks, corpus = build_bm25_index()

    # ── Run some test queries ─────────────────────────────────────
    test_queries = [
        "how to read a file in python",  # common task
        "json dumps indent",  # specific params
        "serialize python objects to json",  # synonym test 👈 BM25 will struggle here
        "asyncio event loop",  # technical term
        "list comprehension filter",  # conceptual
    ]

    print("\n\n🔍 BM25 SEARCH RESULTS\n")
    for q in test_queries:
        results = bm25_search(q, top_k=3, bm25=bm25, chunks=chunks)
        print_results(q, results)

    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🧪 EXPERIMENT: Run the query "serialize python objects to json"
   BM25 won't find json.dumps because it looks for exact words.
   Then in vector_index.py, run the SAME query — notice the 
   difference. That's WHY we need hybrid search in M3.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
