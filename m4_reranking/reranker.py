"""
M4 - Cross-Encoder Reranking
==============================
Takes the top-K candidates from hybrid retrieval (M3)
and reranks them using a cross-encoder for much higher precision.

🧠 WHY RERANKING EXISTS:

  Retrieval is a RECALL problem  → find all possibly relevant chunks
  Reranking is a PRECISION problem → pick the truly best one

  Think of hiring:
    Retrieval  = HR scanning 1000 CVs for keywords → shortlist 20
    Reranking  = hiring manager deeply interviewing those 20 → pick 1

  The cross-encoder is the hiring manager. It reads the query AND
  the chunk together and asks "how directly does this answer the question?"

FREE MODEL: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained specifically for passage reranking
  - MS MARCO = Microsoft Machine Reading Comprehension dataset
  - 6-layer MiniLM = small, fast, surprisingly good
  - Downloads once ~80MB, runs locally, no API key needed
"""

import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

_HERE = Path(__file__).parent.resolve()  # m4_reranking/
sys.path.insert(0, str(_HERE.parent / "m2_indexing"))
sys.path.insert(0, str(_HERE.parent / "m3_retrieval"))

from hybrid_retriever import HybridRetriever, RetrievedChunk

# ── Config ────────────────────────────────────────────────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FETCH_K = 20  # how many candidates to retrieve before reranking
RERANK_TOP_K = 5  # how many to return after reranking


# ── Data Model ────────────────────────────────────────────────────────────────
@dataclass
class RankedChunk:
    """A chunk after reranking — carries both retrieval and rerank scores."""

    # Core content
    chunk_id: str
    text: str
    module_name: str
    section_title: str
    url: str
    token_count: int

    # Retrieval signals (from M3)
    rrf_score: float
    retrieval_rank: int  # rank before reranking
    found_by: str  # "BM25", "Vector", or "BM25 + Vector"

    # Reranking signal (from cross-encoder)
    rerank_score: float = 0.0
    rerank_rank: int = 0  # rank after reranking

    @property
    def rank_changed(self) -> bool:
        return self.retrieval_rank != self.rerank_rank

    @property
    def rank_delta(self) -> int:
        """Positive = moved up, negative = moved down."""
        return self.retrieval_rank - self.rerank_rank


# ── Cross-Encoder Reranker ────────────────────────────────────────────────────


class CrossEncoderReranker:
    """
    Loads a cross-encoder model and reranks a list of retrieved chunks.

    The cross-encoder scores (query, chunk) pairs directly.
    Higher score = more relevant to the query.

    It doesn't produce probabilities — just relative logit scores.
    We normalize them for display but rank on raw scores.
    """

    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model_name = model_name
        self.model = None

    def load(self):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError("pip install sentence-transformers")

        print(f"📦 Loading cross-encoder '{self.model_name}'...")
        print(f"   (downloads ~80MB on first run)")
        self.model = CrossEncoder(self.model_name)
        print(f"✅ Cross-encoder ready\n")
        return self

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = RERANK_TOP_K,
    ) -> List[RankedChunk]:
        """
        Score all (query, chunk) pairs and return top_k reranked results.

        Steps:
          1. Build input pairs: [(query, chunk1_text), (query, chunk2_text), ...]
          2. Cross-encoder scores all pairs in one batch
          3. Sort by score descending
          4. Return top_k as RankedChunk objects with rank metadata
        """
        if not chunks:
            return []

        # ── Step 1: Build pairs ───────────────────────────────────
        # The cross-encoder expects exactly this format:
        # [(query_text, passage_text), ...]
        pairs = [(query, chunk.text) for chunk in chunks]

        # ── Step 2: Score all pairs ───────────────────────────────
        # This is the expensive step — transformer forward pass for each pair.
        # With 20 chunks and MiniLM it takes ~200-500ms on CPU. Fast enough.
        scores = self.model.predict(pairs)

        # ── Step 3: Sort by score ─────────────────────────────────
        scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)

        # ── Step 4: Build RankedChunk objects with rank metadata ──
        results = []
        for new_rank, (score, chunk) in enumerate(scored[:top_k], start=1):
            results.append(
                RankedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    module_name=chunk.module_name,
                    section_title=chunk.section_title,
                    url=chunk.url,
                    token_count=chunk.token_count,
                    rrf_score=chunk.rrf_score,
                    retrieval_rank=chunks.index(chunk) + 1,
                    found_by=chunk.found_by,
                    rerank_score=float(score),
                    rerank_rank=new_rank,
                )
            )

        return results


# ── Full RAG Retrieval Pipeline ───────────────────────────────────────────────


class RAGRetriever:
    """
    The complete retrieval pipeline:
      Hybrid (BM25 + Vector + RRF) → Cross-Encoder Reranker → Top-K

    This is what gets called for every user query in M5.
    """

    def __init__(self):
        self.hybrid = HybridRetriever()
        self.reranker = CrossEncoderReranker()

    def load(self):
        self.hybrid.load()
        self.reranker.load()
        return self

    def retrieve(
        self,
        query: str,
        fetch_k: int = FETCH_K,
        top_k: int = RERANK_TOP_K,
        verbose: bool = False,
    ) -> List[RankedChunk]:
        """
        Full pipeline: hybrid retrieval → reranking → top_k results.
        """
        # Stage 1: Hybrid retrieval — cast a wide net
        candidates = self.hybrid.search(query, fetch_k=fetch_k, top_k=fetch_k)

        # Stage 2: Cross-encoder reranking — precision scoring
        t0 = time.time()
        ranked = self.reranker.rerank(query, candidates, top_k=top_k)
        elapsed = time.time() - t0

        if verbose:
            _print_rerank_debug(query, candidates, ranked, elapsed)

        return ranked


# ── Debug Printer ─────────────────────────────────────────────────────────────


def _print_rerank_debug(
    query: str,
    candidates: List[RetrievedChunk],
    ranked: List[RankedChunk],
    elapsed: float,
):
    W = 50
    print(f"\n{'═' * (W * 2 + 5)}")
    print(f'  QUERY: "{query}"')
    print(f"{'═' * (W * 2 + 5)}")
    print(
        f"  {'BEFORE RERANKING (RRF order)':<{W}} │  {'AFTER RERANKING (cross-encoder)':<{W}}"
    )
    print(f"  {'-' * W} │  {'-' * W}")

    # Show top-5 before vs after
    for i in range(min(5, len(candidates), len(ranked))):
        before = candidates[i]
        after = ranked[i]

        delta = after.rank_delta
        arrow = f"↑{delta}" if delta > 0 else (f"↓{abs(delta)}" if delta < 0 else "→")

        b_line = f"#{i + 1} [{before.module_name}] {before.section_title[:32]}"
        a_line = f"#{after.rerank_rank} {arrow}  [{after.module_name}] {after.section_title[:28]}  score={after.rerank_score:.2f}"

        print(f"  {b_line:<{W}} │  {a_line:<{W}}")

    print(f"\n  ⏱  Reranking {len(candidates)} candidates took {elapsed * 1000:.0f}ms")

    print(f"\n  TOP RESULT AFTER RERANKING:")
    if ranked:
        top = ranked[0]
        print(f"  Module  : {top.module_name} → {top.section_title}")
        print(f"  URL     : {top.url}")
        print(
            f"  Score   : {top.rerank_score:.4f}  (retrieval rank was #{top.retrieval_rank})"
        )
        print(f"  Found by: {top.found_by}")
        print(f"  Preview : {top.text[:250]}...")
    print()


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline = RAGRetriever().load()

    test_queries = [
        "how do I convert a python dict to a json string",
        "what happens when a file does not exist",
        "iterate over two lists at the same time",
        "create directory and all parent folders",
        "run async function from synchronous code",
    ]

    print("\n" + "🔍 " * 10)
    print("FULL RETRIEVAL PIPELINE: Hybrid → Rerank")
    print("🔍 " * 10 + "\n")

    for q in test_queries:
        pipeline.retrieve(q, verbose=True)

    print("""
╔══════════════════════════════════════════════════════════╗
║  🧪 EXPERIMENTS                                         ║
║                                                          ║
║  1. Watch the rank_delta values (↑↑ or ↓↓).            ║
║     A chunk jumping from #8 → #1 means BM25+Vector      ║
║     buried it but the cross-encoder rescued it.         ║
║                                                          ║
║  2. Try FETCH_K = 5 vs FETCH_K = 30.                   ║
║     With 5: reranker has fewer but better candidates.   ║
║     With 30: reranker has more diversity but is slower. ║
║     Which gives better top-1 results?                   ║
║                                                          ║
║  3. Notice reranking time. On CPU with 20 candidates    ║
║     it should be 200-500ms. Acceptable for production.  ║
║     (Enterprise systems use GPU to get it to <50ms)     ║
╚══════════════════════════════════════════════════════════╝
""")
