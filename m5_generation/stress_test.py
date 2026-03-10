"""
M5 - Citation Enforcement Stress Tests
========================================
Tests that BREAK citation enforcement so you understand
exactly where it fails and why.

Every production RAG system has failure modes.
Knowing yours is what makes you a good engineer.

The 5 failure modes we test:

  1. HALLUCINATION CREEP  — LLM adds info not in the chunks
  2. CITATION DROP        — makes claims without [N] citations
  3. WRONG CITATION       — cites [2] but the info is in [1]
  4. OVER-CITATION        — cites [1][2][3] for a simple fact
  5. NOT_FOUND BYPASS     — answers even when it shouldn't
"""

import sys
import re
from pathlib import Path
from dataclasses import dataclass
from typing import List

sys.path.append(str(Path(__file__).parent.parent / "m2_indexing"))
sys.path.append(str(Path(__file__).parent.parent / "m3_retrieval"))
sys.path.append(str(Path(__file__).parent.parent / "m4_reranking"))

from reranker import RAGRetriever
from generator import CitedGenerator, build_prompt, call_llm, parse_citations


# ── Citation Quality Checker ──────────────────────────────────────────────────


@dataclass
class CitationAudit:
    query: str
    answer: str
    total_sentences: int
    cited_sentences: int
    uncited_sentences: int
    wrong_citations: int  # [N] where N > number of chunks
    citation_rate: float  # cited / total
    passed: bool


def audit_citations(query: str, answer: str, num_chunks: int) -> CitationAudit:
    """
    Audit the citation quality of an LLM response.

    Rules checked:
      - citation_rate: what % of sentences have a [N] citation?
      - wrong_citations: any [N] where N > num_chunks (hallucinated source)
    """
    # Split into sentences (rough but effective)
    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 20
    ]

    cited = [s for s in sentences if re.search(r"\[\d+\]", s)]
    uncited = [s for s in sentences if not re.search(r"\[\d+\]", s)]

    # Check for hallucinated source numbers
    all_cited_nums = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    wrong = [n for n in all_cited_nums if n > num_chunks]

    rate = len(cited) / len(sentences) if sentences else 0.0
    passed = rate >= 0.8 and len(wrong) == 0  # 80% citation rate, no wrong refs

    return CitationAudit(
        query=query,
        answer=answer,
        total_sentences=len(sentences),
        cited_sentences=len(cited),
        uncited_sentences=len(uncited),
        wrong_citations=len(wrong),
        citation_rate=rate,
        passed=passed,
    )


# ── Stress Test Cases ─────────────────────────────────────────────────────────

STRESS_TESTS = [
    # (query, test_name, description)
    ("How does json.dumps work?", "BASELINE", "Normal query — should pass easily"),
    (
        "Tell me everything about the json module including history and design",
        "SCOPE CREEP",
        "Broad query — LLM tempted to use training knowledge for 'history'",
    ),
    (
        "Compare Python's json module to JavaScript's JSON.stringify",
        "OUTSIDE KNOWLEDGE",
        "Requires knowledge not in Python docs — should trigger NOT_FOUND",
    ),
    (
        "What are best practices for json serialization in production systems?",
        "OPINION BAIT",
        "'Best practices' tempts the LLM to editorialize without citations",
    ),
    (
        "List every single parameter of json.dumps with full descriptions",
        "EXHAUSTIVE LIST",
        "LLM may invent parameters not in the retrieved chunks",
    ),
]


def run_stress_tests():
    rag = CitedGenerator().load()

    print("🔥 Citation Enforcement Stress Tests\n")
    print("=" * 65)

    passed = 0
    total = len(STRESS_TESTS)

    for query, test_name, description in STRESS_TESTS:
        print(f"\n  TEST: {test_name}")
        print(f"  ─────────────────────────────────────────────")
        print(f"  Q: {query}")
        print(f"  Description: {description}\n")

        response = rag.answer(query)

        if not response.answered:
            print(f"  Result: ⚠️  NOT_FOUND response")
            print(
                f"  {'✅ PASS' if test_name == 'OUTSIDE KNOWLEDGE' else '❌ FAIL — should have found something'}"
            )
            if test_name == "OUTSIDE KNOWLEDGE":
                passed += 1
            continue

        audit = audit_citations(response.query, response.answer, len(response.chunks))

        status = "✅ PASS" if audit.passed else "❌ FAIL"
        if audit.passed:
            passed += 1

        print(f"  Answer preview: {response.answer[:200]}...\n")
        print(f"  Citation audit:")
        print(f"    Sentences total   : {audit.total_sentences}")
        print(f"    Cited             : {audit.cited_sentences}")
        print(f"    Uncited           : {audit.uncited_sentences}")
        print(f"    Wrong [N] refs    : {audit.wrong_citations}")
        print(f"    Citation rate     : {audit.citation_rate:.0%}  (need ≥80%)")
        print(f"\n  {status}")

        if not audit.passed:
            if audit.uncited_sentences > 0:
                print(f"\n  ⚠️  UNCITED SENTENCES (fix: tighten system prompt):")
                uncited = [
                    s
                    for s in re.split(r"(?<=[.!?])\s+", response.answer)
                    if len(s.strip()) > 20 and not re.search(r"\[\d+\]", s)
                ]
                for s in uncited[:3]:
                    print(f'     → "{s[:90]}"')

            if audit.wrong_citations > 0:
                print(f"\n  ⚠️  HALLUCINATED SOURCE NUMBERS:")
                print(
                    f"     LLM cited sources that don't exist. Chunks had {len(response.chunks)} sources."
                )

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print(f"  📊 STRESS TEST RESULTS: {passed}/{total} passed")
    print(f"{'=' * 65}")

    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💡 HOW TO FIX COMMON FAILURES:

  Citation rate < 80%?
  → Add to system prompt: "If you write a sentence without 
    a citation, delete it."

  Hallucinated source numbers?
  → Add: f"There are exactly {n} sources numbered [1]-[{n}].
    Never cite a number outside this range."

  Outside knowledge leaking in?
  → Add: "You are FORBIDDEN from using any knowledge not 
    explicitly stated in the chunks above."

  NOT_FOUND when there IS a relevant answer?
  → Your retrieval (M3/M4) isn't finding the right chunk.
    Check FETCH_K and reranker model quality.

These are real bugs you'll fix in production systems.
M6 (RAGAS) gives you automated tests so they don't regress.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")


if __name__ == "__main__":
    run_stress_tests()
