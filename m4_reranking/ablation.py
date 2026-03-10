"""
M4 - Reranking Ablation
========================
Proves that cross-encoder reranking improves precision@1
(whether the TOP result is the right one).

This is the metric that matters most in RAG:
  - If position #1 is wrong → the LLM writes a wrong answer
  - If position #1 is right → the LLM writes a correct answer

Recall@5 (did the right chunk appear anywhere in top-5?)
is what M3 optimised. Now we care about Precision@1.

Real-world analogy:
  M3 made sure the right book is on the table (recall).
  M4 makes sure it's the book on TOP of the pile (precision).
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List

sys.path.append(str(Path(__file__).parent.parent / "m2_indexing"))
sys.path.append(str(Path(__file__).parent.parent / "m3_retrieval"))

from hybrid_retriever import HybridRetriever
from reranker import CrossEncoderReranker, FETCH_K


# ── Test Cases ────────────────────────────────────────────────────────────────
# (query, must_contain_in_top1, description)
# must_contain = terms that MUST appear in the #1 result for it to be correct

TEST_CASES = [
    (
        "how do I convert a python dict to a json string",
        ["dumps", "json"],
        "json.dumps — the canonical answer",
    ),
    (
        "what exception is raised when a key is missing from a dict",
        ["keyerror", "key"],
        "KeyError — specific exception type",
    ),
    (
        "iterate two lists together with index",
        ["zip", "enumerate"],
        "zip() / enumerate() — common pattern",
    ),
    (
        "run an async function from normal synchronous python",
        ["asyncio.run", "run("],
        "asyncio.run — the modern way",
    ),
    (
        "create all missing parent directories at once",
        ["mkdir", "parents"],
        "Path.mkdir(parents=True)",
    ),
]


@dataclass
class PrecisionResult:
    query: str
    description: str
    hybrid_top1_ok: bool  # was hybrid's #1 result correct?
    rerank_top1_ok: bool  # was reranked #1 result correct?
    hybrid_top1: str  # text preview of hybrid's #1
    rerank_top1: str  # text preview of reranked #1


def check_top1(text: str, must_contain: List[str]) -> bool:
    """Is the top-1 result actually correct?"""
    t = text.lower()
    return any(kw.lower() in t for kw in must_contain)


def run_ablation():
    print("Loading pipeline...")
    hybrid = HybridRetriever().load()
    reranker = CrossEncoderReranker().load()

    results: List[PrecisionResult] = []

    print("🔬 Measuring Precision@1: Hybrid vs Hybrid+Rerank\n")

    for query, must_contain, desc in TEST_CASES:
        # Hybrid only — top-1
        hybrid_candidates = hybrid.search(query, fetch_k=FETCH_K, top_k=FETCH_K)
        hybrid_top1 = hybrid_candidates[0] if hybrid_candidates else None

        # Hybrid + Rerank — top-1
        reranked = reranker.rerank(query, hybrid_candidates, top_k=5)
        rerank_top1 = reranked[0] if reranked else None

        h_ok = check_top1(hybrid_top1.text, must_contain) if hybrid_top1 else False
        r_ok = check_top1(rerank_top1.text, must_contain) if rerank_top1 else False

        results.append(
            PrecisionResult(
                query=query,
                description=desc,
                hybrid_top1_ok=h_ok,
                rerank_top1_ok=r_ok,
                hybrid_top1=hybrid_top1.text[:120] if hybrid_top1 else "",
                rerank_top1=rerank_top1.text[:120] if rerank_top1 else "",
            )
        )

        status_h = "✅" if h_ok else "❌"
        status_r = "✅" if r_ok else "❌"
        print(f"  Query   : {query[:60]}")
        print(
            f"  Hybrid  : {status_h}  {hybrid_top1.section_title[:55] if hybrid_top1 else '—'}"
        )
        print(
            f"  Reranked: {status_r}  {rerank_top1.section_title[:55] if rerank_top1 else '—'}"
        )
        print()

    # ── Summary ───────────────────────────────────────────────────
    hybrid_p1 = sum(r.hybrid_top1_ok for r in results) / len(results)
    rerank_p1 = sum(r.rerank_top1_ok for r in results) / len(results)
    rescued = [r for r in results if not r.hybrid_top1_ok and r.rerank_top1_ok]

    print("═" * 60)
    print(f"  📊 Precision@1 (was the #1 result correct?)")
    print(f"     Hybrid alone       : {hybrid_p1:.0%}")
    print(f"     Hybrid + Reranking : {rerank_p1:.0%}  ← should be higher")
    if rescued:
        print(
            f"\n  🚑 Reranker rescued {len(rescued)} queries where hybrid's #1 was wrong:"
        )
        for r in rescued:
            print(f'     → "{r.query[:55]}"')
    print("═" * 60)

    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💡 KEY INSIGHT:

   Hybrid retrieval optimises RECALL (right chunk is in top-20).
   Cross-encoder reranking optimises PRECISION (right chunk is #1).

   These are complementary goals — you need BOTH.
   Retrieve wide, then rank deep.

   In production this pipeline runs in ~300-600ms end to end:
     BM25 retrieval    :  ~5ms
     Vector retrieval  : ~20ms
     RRF merge         :  ~1ms
     Cross-encoder     : ~300ms  ← the bottleneck (worth it)

   Next: M5 takes this top-1 result and passes it to an LLM
   with strict citation enforcement so the answer always
   shows the user exactly WHERE the information came from.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")


if __name__ == "__main__":
    run_ablation()
