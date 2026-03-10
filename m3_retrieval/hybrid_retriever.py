"""
M3 - Hybrid Retrieval with Reciprocal Rank Fusion (RRF)
=========================================================
Combines BM25 (keyword) + Vector (semantic) results into
one ranked list that beats either method alone.

🧠 WHY RRF SPECIFICALLY?

  Other merging approaches you might think of:

  ❌ Average scores:  BM25 scores (0-15) vs Vector scores (0-1)
                      completely different scales → unfair comparison

  ❌ Normalize then average: Better, but sensitive to outliers.
                              One bad top result poisons the pool.

  ✅ RRF: Only cares about RANK (position), not raw score.
          Rank 1 is rank 1 whether BM25 scored it 14.3 or 0.99.
          Scale-free, outlier-resistant, works every time.

  RRF was proven in the 2009 paper "Reciprocal Rank Fusion Outperforms
  Condorcet and Individual Rank Learning Methods" — and it's still the
  go-to method in production systems today.

The k=60 constant:
  - Acts as a "floor" so rank #1 isn't astronomically better than rank #2
  - Empirically found to work well across many domains
  - You can tune it, but 60 is almost always fine

Real-world analogy:
  Two restaurant critics both reviewed 50 restaurants.
  Critic A (BM25) ranked by menu keywords.
  Critic B (Vector) ranked by vibe/cuisine type.
  RRF: "Which restaurants did BOTH critics rank highly? Go there."
"""

import json
import pickle
import sys
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple
from dataclasses import dataclass, field

_HERE = Path(__file__).parent.resolve()  # m3_retrieval/

# Add sibling modules to path using absolute references
sys.path.insert(0, str(_HERE.parent / "m2_indexing"))

from bm25_index import bm25_search, load_bm25_index
from vector_index import VectorIndex

# ── RRF Config ────────────────────────────────────────────────────────────────
RRF_K = 60  # the smoothing constant (don't change unless experimenting)
FETCH_K = 20  # how many results to fetch from each retriever before merging
# fetch more → better recall, but more to rerank in M4
FINAL_TOP_K = 5  # final number of chunks returned to the user


# ── Data Model ────────────────────────────────────────────────────────────────
@dataclass
class RetrievedChunk:
    """A chunk with full retrieval provenance — how and why it was retrieved."""

    chunk_id: str
    text: str
    module_name: str
    section_title: str
    url: str
    token_count: int

    # Scores from each retriever (None if not retrieved by that method)
    bm25_score: float | None = None
    vector_score: float | None = None

    # RRF intermediate values (great for debugging)
    bm25_rank: int | None = None
    vector_rank: int | None = None
    bm25_rrf: float = 0.0  # contribution from BM25
    vector_rrf: float = 0.0  # contribution from vector
    rrf_score: float = 0.0  # final combined score

    # Which retrievers found this chunk?
    @property
    def found_by(self) -> str:
        sources = []
        if self.bm25_rank is not None:
            sources.append("BM25")
        if self.vector_rank is not None:
            sources.append("Vector")
        return " + ".join(sources) if sources else "unknown"


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────


def reciprocal_rank_fusion(
    bm25_results: List[dict],
    vector_results: List[dict],
    k: int = RRF_K,
) -> List[RetrievedChunk]:
    """
    Merge two ranked lists using RRF.

    Steps:
      1. Build a registry of all unique chunks seen across both lists
      2. For each chunk, look up its rank in each list
      3. Compute RRF contribution: 1 / (rank + k)
      4. Sum contributions → final RRF score
      5. Sort by RRF score descending
    """

    # ── Step 1: Registry of all unique chunks ────────────────────
    registry: Dict[str, RetrievedChunk] = {}

    for rank, r in enumerate(bm25_results, start=1):
        cid = r["chunk_id"]
        if cid not in registry:
            registry[cid] = RetrievedChunk(
                chunk_id=cid,
                text=r["text"],
                module_name=r["module_name"],
                section_title=r["section_title"],
                url=r["url"],
                token_count=r["token_count"],
            )
        registry[cid].bm25_score = r["bm25_score"]
        registry[cid].bm25_rank = rank

    for rank, r in enumerate(vector_results, start=1):
        cid = r["chunk_id"]
        if cid not in registry:
            registry[cid] = RetrievedChunk(
                chunk_id=cid,
                text=r["text"],
                module_name=r["module_name"],
                section_title=r["section_title"],
                url=r["url"],
                token_count=r["token_count"],
            )
        registry[cid].vector_score = r["vector_score"]
        registry[cid].vector_rank = rank

    # ── Step 2 & 3: Compute RRF scores ───────────────────────────
    for chunk in registry.values():
        if chunk.bm25_rank is not None:
            chunk.bm25_rrf = 1.0 / (chunk.bm25_rank + k)
        if chunk.vector_rank is not None:
            chunk.vector_rrf = 1.0 / (chunk.vector_rank + k)
        chunk.rrf_score = chunk.bm25_rrf + chunk.vector_rrf

    # ── Step 4: Sort by RRF score ─────────────────────────────────
    ranked = sorted(registry.values(), key=lambda c: c.rrf_score, reverse=True)
    return ranked


# ── Main Hybrid Retriever ─────────────────────────────────────────────────────


class HybridRetriever:
    """
    The core retrieval engine for our RAG system.

    Usage:
        retriever = HybridRetriever()
        retriever.load()
        results = retriever.search("how do I read a JSON file?")
    """

    def __init__(self):
        self.bm25 = None
        self.chunks = None
        self.vector = None

    def load(self):
        """Load both indexes from disk."""
        print("📦 Loading BM25 index...")
        self.bm25, self.chunks, _ = load_bm25_index()

        print("📦 Loading vector index...")
        self.vector = VectorIndex().load()

        print("✅ HybridRetriever ready\n")
        return self

    def search(
        self,
        query: str,
        fetch_k: int = FETCH_K,
        top_k: int = FINAL_TOP_K,
        verbose: bool = False,
    ) -> List[RetrievedChunk]:
        """
        Full hybrid search pipeline:
          1. BM25 retrieval (fetch_k results)
          2. Vector retrieval (fetch_k results)
          3. RRF merge
          4. Return top_k
        """

        # ── Stage 1: Retrieve from both ───────────────────────────
        bm25_results = bm25_search(
            query, top_k=fetch_k, bm25=self.bm25, chunks=self.chunks
        )
        vector_results = self.vector.search(query, top_k=fetch_k)

        # ── Stage 2: RRF merge ────────────────────────────────────
        merged = reciprocal_rank_fusion(bm25_results, vector_results)

        if verbose:
            _print_fusion_debug(query, bm25_results, vector_results, merged[:top_k])

        return merged[:top_k]


# ── Debug Printer ──────────────────────────────────────────────────────────────


def _print_fusion_debug(
    query: str,
    bm25_results: List[dict],
    vector_results: List[dict],
    final: List[RetrievedChunk],
):
    """
    Shows the full fusion process so you can see exactly
    how each chunk's final rank was calculated.
    """
    W = 52

    print(f"\n{'═' * (W * 2 + 5)}")
    print(f'  HYBRID SEARCH: "{query}"')
    print(f"{'═' * (W * 2 + 5)}")
    print(f"  {'BM25 TOP-5':<{W}} │  {'VECTOR TOP-5':<{W}}")
    print(f"  {'-' * W} │  {'-' * W}")

    for i in range(5):
        b = bm25_results[i] if i < len(bm25_results) else None
        v = vector_results[i] if i < len(vector_results) else None
        bl = f"#{i + 1} [{b['module_name']}] {b['section_title'][:35]}" if b else "—"
        vl = f"#{i + 1} [{v['module_name']}] {v['section_title'][:35]}" if v else "—"
        print(f"  {bl:<{W}} │  {vl:<{W}}")

    print(f"\n  {'─' * 40}")
    print(f"  RRF MERGED RESULTS")
    print(f"  {'─' * 40}")

    for i, chunk in enumerate(final, 1):
        print(
            f"\n  [{i}] rrf={chunk.rrf_score:.5f}  "
            f"(bm25_rrf={chunk.bm25_rrf:.5f} + vec_rrf={chunk.vector_rrf:.5f})"
        )
        print(f"       found_by : {chunk.found_by}")
        print(f"       module   : {chunk.module_name} → {chunk.section_title[:55]}")
        print(f"       url      : {chunk.url}")
        print(f"       preview  : {chunk.text[:150]}...")

    print()


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    retriever = HybridRetriever().load()

    test_queries = [
        # These show hybrid beating either method alone:
        "serialize python objects to json string",  # semantic win
        "json dumps indent separators",  # keyword win
        "handle file not found error",  # both needed
        "repeat items from iterable",  # synonym test
        "create nested directory",  # common task
    ]

    for q in test_queries:
        retriever.search(q, verbose=True)

    print("""
╔══════════════════════════════════════════════════════════╗
║  🧪 EXPERIMENTS                                         ║
║                                                          ║
║  1. Change RRF_K = 1  → rank #1 dominates completely    ║
║     Change RRF_K = 200 → all ranks treated almost equal ║
║     What happens to result quality?                      ║
║                                                          ║
║  2. Change FETCH_K = 5  → less candidates to merge      ║
║     Change FETCH_K = 50 → more candidates               ║
║     Notice: recall↑ but noise↑ too (M4 reranker fixes!) ║
║                                                          ║
║  3. Look at "found_by" field in results.                 ║
║     Chunks found by BOTH methods → highest confidence   ║
║     Chunks found by ONE method   → rescued by the other ║
╚══════════════════════════════════════════════════════════╝
""")
