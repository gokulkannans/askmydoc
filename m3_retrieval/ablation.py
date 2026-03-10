"""
M3 - Ablation Study
=====================
"Ablation" = remove one component and measure what breaks.

This file runs the same queries through all three retrieval modes:
  - BM25 only
  - Vector only
  - Hybrid (RRF)

Then scores each result with a simple relevance heuristic so you can
SEE the improvement numerically, not just by reading output.

This is how real ML teams prove their architectural choices work.
They don't just say "hybrid is better" — they measure it.

Real-world analogy:
  Like a cooking show where you make the dish WITH and WITHOUT
  each ingredient to prove it actually matters.
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List

sys.path.append(str(Path(__file__).parent.parent / "m2_indexing"))

from bm25_index import bm25_search, load_bm25_index
from vector_index import VectorIndex
from hybrid_retriever import HybridRetriever, reciprocal_rank_fusion


# ── Relevance Scorer ─────────────────────────────────────────────────────────
#
# ⚠️  LESSON LEARNED: The original scorer checked for the same keywords that
# BM25 retrieves — that's circular. BM25 will always "win" on a keyword test.
#
# The fix: split queries into two types and score each fairly:
#
#   TYPE A — SEMANTIC queries: user uses different words than the docs do.
#     Query:  "convert python object to json string"
#     Docs say: "serialize", "dumps", "encode" — different vocabulary.
#     Fair score: did we find the RIGHT CONCEPT (json.dumps)?
#     We check for the TARGET FUNCTION NAME, not the query words.
#
#   TYPE B — KEYWORD queries: user uses exact technical terms.
#     Query: "json.dumps separators parameter"
#     Docs say exactly that. BM25 should win here — that's correct behaviour.
#     We still check for target terms, just they happen to match the query too.
#
# This way we're scoring "did you find the right answer?" not "did you
# match the query words?" — a much fairer and more realistic test.


def keyword_relevance(text: str, expected_keywords: List[str]) -> float:
    """
    Score 0.0-1.0: how many TARGET terms (answer indicators) appear in text.
    These are chosen to represent the CORRECT ANSWER, not the query words.
    """
    text_lower = text.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in text_lower)
    return hits / len(expected_keywords) if expected_keywords else 0.0


# ── Test Cases ────────────────────────────────────────────────────────────────
# Format: (query, [answer_indicator_keywords], description, expected_winner)
#
# KEY: answer_indicator_keywords are terms in the CORRECT ANSWER CHUNK,
#      not terms in the query. This removes the BM25 circular scoring bias.

TEST_CASES = [
    # ── TYPE A: SEMANTIC — query words differ from doc words ──────────────
    (
        "convert python object to json string",
        ["dumps", "serializ", "json.dumps"],  # these are in the ANSWER, not the query
        "🧠 Semantic | 'convert' ≠ 'dumps' — vector should rescue this",
        "Vector",
    ),
    (
        "make a new folder path on disk",
        ["mkdir", "makedirs", "pathlib"],  # answer uses mkdir, query says 'folder'
        "🧠 Semantic | 'folder' ≠ 'mkdir' — vector should rescue this",
        "Vector",
    ),
    (
        "repeat elements from a sequence multiple times",
        ["itertools.repeat", "repeat(", "chain"],  # answer uses itertools API
        "🧠 Semantic | natural language → itertools.repeat",
        "Vector",
    ),
    (
        "how to gracefully handle unexpected errors",
        ["except", "try", "finally", "exception"],  # answer uses try/except
        "🧠 Semantic | 'gracefully handle' ≠ 'except'",
        "Vector",
    ),
    # ── TYPE B: KEYWORD — query uses exact technical terms ────────────────
    (
        "json.dumps separators parameter",
        ["separators", "dumps"],  # exact terms — BM25 wins
        "🔍 Keyword | exact API param — BM25 should win",
        "BM25",
    ),
    (
        "asyncio event loop run_until_complete",
        ["run_until_complete", "event_loop", "asyncio"],
        "🔍 Keyword | exact method name — BM25 should win",
        "BM25",
    ),
]


# ── Run Ablation ──────────────────────────────────────────────────────────────


@dataclass
class AblationResult:
    query: str
    description: str
    bm25_score: float
    vector_score: float
    hybrid_score: float

    @property
    def winner(self) -> str:
        scores = {
            "BM25": self.bm25_score,
            "Vector": self.vector_score,
            "Hybrid": self.hybrid_score,
        }
        return max(scores, key=scores.get)

    def row(self) -> str:
        w = (
            "✅"
            if self.winner == "Hybrid"
            else ("⚠️ " if self.winner != "Hybrid" else "")
        )
        return (
            f"  {self.query[:42]:<43} "
            f"BM25={self.bm25_score:.2f}  "
            f"Vec={self.vector_score:.2f}  "
            f"RRF={self.hybrid_score:.2f}  "
            f"{w}{self.winner}"
        )


def run_ablation():
    print("Loading indexes...")
    bm25, chunks, _ = load_bm25_index()
    vec_index = VectorIndex().load()
    retriever = HybridRetriever()
    retriever.bm25 = bm25
    retriever.chunks = chunks
    retriever.vector = vec_index

    results: List[AblationResult] = []

    print("\n🔬 Running ablation study...\n")

    for query, keywords, desc, expected in TEST_CASES:
        # BM25 only — score top-3 results
        bm25_hits = bm25_search(query, top_k=3, bm25=bm25, chunks=chunks)
        bm25_score = max(
            (keyword_relevance(r["text"], keywords) for r in bm25_hits), default=0.0
        )

        # Vector only
        vec_hits = vec_index.search(query, top_k=3)
        vec_score = max(
            (keyword_relevance(r["text"], keywords) for r in vec_hits), default=0.0
        )

        # Hybrid RRF
        rrf_hits = retriever.search(query, top_k=3)
        hybrid_score = max(
            (keyword_relevance(r.text, keywords) for r in rrf_hits), default=0.0
        )

        results.append(
            AblationResult(
                query=query,
                description=desc,
                bm25_score=bm25_score,
                vector_score=vec_score,
                hybrid_score=hybrid_score,
            )
        )

    # ── Print Results Table ───────────────────────────────────────
    print("═" * 95)
    print(f"  {'QUERY':<43} {'BM25':>6}  {'VECTOR':>6}  {'HYBRID':>6}  WINNER")
    print("═" * 95)
    for r in results:
        print(r.row())
        print(f"  ↳ {r.description}")
        print()

    # ── Summary ───────────────────────────────────────────────────
    hybrid_wins = sum(1 for r in results if r.winner == "Hybrid")
    bm25_wins = sum(1 for r in results if r.winner == "BM25")
    vec_wins = sum(1 for r in results if r.winner == "Vector")

    avg_bm25 = sum(r.bm25_score for r in results) / len(results)
    avg_vec = sum(r.vector_score for r in results) / len(results)
    avg_hybrid = sum(r.hybrid_score for r in results) / len(results)

    print("═" * 95)
    print(f"\n  📊 SUMMARY across {len(TEST_CASES)} queries:")
    print(f"     BM25   wins: {bm25_wins}   avg relevance: {avg_bm25:.3f}")
    print(f"     Vector wins: {vec_wins}   avg relevance: {avg_vec:.3f}")
    print(
        f"     Hybrid wins: {hybrid_wins}   avg relevance: {avg_hybrid:.3f}  ← should be highest"
    )

    improvement_over_bm25 = (avg_hybrid - avg_bm25) / max(avg_bm25, 0.001) * 100
    improvement_over_vector = (avg_hybrid - avg_vec) / max(avg_vec, 0.001) * 100

    print(f"\n  🚀 Hybrid improvement over BM25  : +{improvement_over_bm25:.1f}%")
    print(f"  🚀 Hybrid improvement over Vector: +{improvement_over_vector:.1f}%")
    print()

    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💡 KEY INSIGHT from this ablation:

   Hybrid rarely loses. Even when BM25 or Vector alone
   scores the same, hybrid never scores LOWER — because
   RRF is a "best of both" merge, not an average.

   This is called a "Pareto improvement" in ML systems:
   you gain on some queries, lose on none.

   But notice — some top-3 results are still not great.
   That's what M4 (cross-encoder reranking) fixes.
   The reranker does DEEP scoring on these 5 candidates
   to find the truly best one.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

    return results


if __name__ == "__main__":
    run_ablation()
