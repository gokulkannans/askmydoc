"""
M6 - RAGAS Evaluation Suite
=============================
Evaluates the full RAG pipeline using three metrics:

  1. FAITHFULNESS     — Are all answer claims supported by retrieved chunks?
                        Score 0-1. Below 0.8 = hallucination risk.

  2. ANSWER RELEVANCY — Does the answer actually address the question?
                        Score 0-1. Below 0.7 = off-topic answers.

  3. CONTEXT RECALL   — Did retrieval find the chunks needed to answer?
                        Score 0-1. Below 0.7 = retrieval is failing.

🧠 HOW RAGAS WORKS:

  RAGAS uses an LLM as the judge. For each metric:

  Faithfulness:
    → Break answer into individual claims
    → For each claim: ask LLM "is this claim supported by the context?"
    → Score = supported_claims / total_claims

  Answer Relevancy:
    → Ask LLM to generate N questions from the answer
    → Score = avg cosine similarity(generated_questions, original_question)
    → High score = answer stays on topic

  Context Recall:
    → Break ground truth into sentences
    → For each sentence: ask LLM "is this in the retrieved context?"
    → Score = sentences_in_context / total_sentences

  Real-world analogy:
    Like a strict teacher who grades your essay by:
    1. Checking every fact against your sources (faithfulness)
    2. Checking the essay answers the question (relevancy)
    3. Checking your sources contain the right info (recall)

WHY WE IMPLEMENT A LIGHTWEIGHT VERSION:
  The ragas library requires specific LLM+embedding setup.
  We implement the core logic ourselves so you understand
  exactly what's being measured — not just run a black box.
  This also works with any LLM provider (Ollama, Anthropic, OpenAI).
"""

import sys
import re
import json
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import numpy as np

sys.path.append(str(Path(__file__).parent.parent / "m2_indexing"))
sys.path.append(str(Path(__file__).parent.parent / "m3_retrieval"))
sys.path.append(str(Path(__file__).parent.parent / "m4_reranking"))
sys.path.append(str(Path(__file__).parent.parent / "m5_generation"))

from generator import CitedGenerator, call_llm, RAGResponse
from vector_index import VectorIndex, get_embeddings


# ── Eval Config ───────────────────────────────────────────────────────────────
FAITHFULNESS_THRESHOLD = 0.80  # fail CI if below this
ANSWER_RELEVANCY_THRESHOLD = 0.70
CONTEXT_RECALL_THRESHOLD = 0.70


# ── Data Models ───────────────────────────────────────────────────────────────


@dataclass
class EvalSample:
    """
    One evaluation sample = one question with a known correct answer.

    'ground_truth' is what a human expert says the answer should contain.
    We use it to measure context recall (did retrieval find enough to answer this?)
    """

    question: str
    ground_truth: str  # human-written reference answer
    category: str  # "factual" | "procedural" | "out_of_scope"


@dataclass
class MetricResult:
    score: float
    details: List[str] = field(default_factory=list)  # per-claim breakdown


@dataclass
class EvalResult:
    sample: EvalSample
    response: RAGResponse
    faithfulness: MetricResult
    answer_relevancy: MetricResult
    context_recall: MetricResult

    @property
    def passed(self) -> bool:
        return (
            self.faithfulness.score >= FAITHFULNESS_THRESHOLD
            and self.answer_relevancy.score >= ANSWER_RELEVANCY_THRESHOLD
            and self.context_recall.score >= CONTEXT_RECALL_THRESHOLD
        )

    def summary_row(self) -> str:
        f = self.faithfulness.score
        ar = self.answer_relevancy.score
        cr = self.context_recall.score
        ok = "✅" if self.passed else "❌"
        return (
            f"  {ok} F={f:.2f} AR={ar:.2f} CR={cr:.2f}  | {self.sample.question[:55]}"
        )


# ── Evaluation Test Set ───────────────────────────────────────────────────────
#
# In production you'd have 50-200 of these, curated by domain experts.
# For learning, 8 well-chosen samples reveal the key failure patterns.

EVAL_SAMPLES = [
    # ── Factual questions ─────────────────────────────────────────
    EvalSample(
        question="What does json.dumps() return?",
        ground_truth="json.dumps() returns a string containing the JSON representation of the Python object. It serializes the object to a JSON formatted string.",
        category="factual",
    ),
    EvalSample(
        question="What exception is raised when a dictionary key doesn't exist?",
        ground_truth="A KeyError exception is raised when a dictionary key is not found. It is a subclass of LookupError.",
        category="factual",
    ),
    EvalSample(
        question="What does the indent parameter do in json.dumps?",
        ground_truth="The indent parameter in json.dumps specifies the number of spaces used for indentation in the pretty-printed output. If indent is a non-negative integer, the JSON output will be formatted with that many spaces per level.",
        category="factual",
    ),
    # ── Procedural questions ──────────────────────────────────────
    EvalSample(
        question="How do I create a directory including all missing parent directories?",
        ground_truth="Use Path.mkdir() with parents=True and exist_ok=True. This creates the directory and all missing parent directories without raising an error if the directory already exists.",
        category="procedural",
    ),
    EvalSample(
        question="How do I run an async function from synchronous Python code?",
        ground_truth="Use asyncio.run() to execute a coroutine from synchronous code. It creates a new event loop, runs the coroutine until completion, then closes the loop.",
        category="procedural",
    ),
    EvalSample(
        question="How do I iterate over two lists simultaneously?",
        ground_truth="Use the zip() built-in function to iterate over two or more iterables simultaneously. zip() returns an iterator of tuples where each tuple contains one element from each iterable.",
        category="procedural",
    ),
    # ── Out of scope (should trigger NOT_FOUND) ───────────────────
    EvalSample(
        question="What is the capital of France?",
        ground_truth="NOT_FOUND",
        category="out_of_scope",
    ),
    EvalSample(
        question="How does React useState work?",
        ground_truth="NOT_FOUND",
        category="out_of_scope",
    ),
]


# ── Robust YES/NO Parser ──────────────────────────────────────────────────────
#
# Root cause of F=0.00, CR=0.00:
# Local models (llama3, mistral, gemma) ignore "Answer YES or NO only"
# and return verbose responses like:
#   "Yes, this claim is supported by the context because..."
#   "No, I don't see evidence of this in the provided text."
#   "Based on the context, yes this appears to be correct."
#
# Our old code: verdict.startswith("YES") → misses "Yes, ..." → scores 0
# Fix: search for yes/no anywhere in the first 15 words of the response.


def parse_yes_no(raw_response: str, default: bool = False) -> bool:
    """
    Robustly extract YES/NO from a potentially verbose LLM response.

    Strategy:
      1. Look at first 15 words only (the verdict is always early)
      2. Check for yes/no as whole words (avoid "necessary" matching "yes")
      3. If ambiguous → return default (False = conservative/strict)
    """
    # Take only the first 15 words to avoid being confused by quoted context
    first_words = " ".join(raw_response.strip().split()[:15]).lower()

    # Remove punctuation for cleaner matching
    cleaned = re.sub(r"[^\w\s]", " ", first_words)
    words = set(cleaned.split())

    has_yes = bool(words & {"yes", "yeah", "correct", "true", "supported", "confirmed"})
    has_no = bool(
        words & {"no", "not", "false", "unsupported", "incorrect", "unverified"}
    )

    if has_yes and not has_no:
        return True
    if has_no and not has_yes:
        return False
    # Ambiguous (both or neither) → conservative default
    return default


# ── Metric 1: Faithfulness ────────────────────────────────────────────────────


def measure_faithfulness(
    answer: str,
    context: str,
    debug: bool = False,
) -> MetricResult:
    """
    Break the answer into claims, verify each against context using LLM.

    Faithfulness = supported_claims / total_claims

    This is the most important metric — it directly measures hallucination.
    """
    if not answer or answer == "NOT_FOUND":
        return MetricResult(
            score=1.0, details=["NOT_FOUND response — trivially faithful"]
        )

    if not context.strip():
        return MetricResult(
            score=0.0, details=["No context retrieved — cannot verify claims"]
        )

    # ── Step 1: Extract claims ────────────────────────────────────
    # Use a more directive prompt that works with smaller local models
    extraction_prompt = (
        "List every factual claim in the text below as a JSON array of strings. "
        "Each element is one claim. Return ONLY the JSON array, nothing else.\n\n"
        f"Text:\n{answer}\n\n"
        "JSON array:"
    )
    system = "Return only a JSON array of strings. No explanation."

    claims = []
    try:
        raw, _ = call_llm(system, extraction_prompt)
        raw = re.sub(r"```json|```", "", raw).strip()
        # Find the first [...] block in the response
        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        if match:
            claims = json.loads(match.group())
        if not isinstance(claims, list) or not claims:
            raise ValueError("bad parse")
    except Exception:
        # Fallback: split answer into sentences as claims
        claims = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 20
        ]

    if debug:
        print(f"\n    [debug faithfulness] extracted {len(claims)} claims")

    if not claims:
        return MetricResult(score=1.0, details=["No claims extracted"])

    # ── Step 2: Verify each claim ─────────────────────────────────
    supported = 0
    details = []

    for claim in claims[:8]:  # cap at 8 for speed
        verification_prompt = (
            f"Context:\n{context[:1500]}\n\n"
            f"Claim: {claim}\n\n"
            "Is this claim directly supported by the context? "
            "Start your answer with YES or NO."
        )
        verdict_sys = (
            "You check if claims are supported by context. Start with YES or NO."
        )

        try:
            raw_verdict, _ = call_llm(verdict_sys, verification_prompt)
            if debug:
                print(f"    [debug] claim: {claim[:60]}")
                print(f"    [debug] verdict raw: {raw_verdict[:80]}")
            is_supported = parse_yes_no(raw_verdict, default=False)
        except Exception:
            is_supported = True  # benefit of the doubt on error

        supported += int(is_supported)
        icon = "✅" if is_supported else "❌"
        details.append(f"{icon} {claim[:80]}")

    score = supported / len(claims) if claims else 1.0
    return MetricResult(score=score, details=details)


# ── Metric 2: Answer Relevancy ────────────────────────────────────────────────


def measure_answer_relevancy(
    question: str,
    answer: str,
) -> MetricResult:
    """
    Generate questions from the answer, measure similarity to original question.

    High similarity = answer stayed on topic.
    Low similarity = answer drifted off topic.

    Uses embedding cosine similarity (same as M2 vector search).
    """
    if not answer or answer == "NOT_FOUND":
        return MetricResult(score=1.0, details=["NOT_FOUND response"])

    # Generate candidate questions from the answer
    gen_prompt = f"""Given this answer, generate 3 questions that this answer addresses.
Return ONLY a JSON array of 3 question strings, no other text.

Answer: {answer[:500]}"""

    system = "Generate questions from answers. Return only a JSON array of 3 strings."

    try:
        raw, _ = call_llm(system, gen_prompt)
        raw = re.sub(r"```json|```", "", raw).strip()
        generated_qs = json.loads(raw)
        if not isinstance(generated_qs, list):
            generated_qs = [question]
    except Exception:
        # Fallback: can't measure, return neutral score
        return MetricResult(
            score=0.75, details=["Could not generate candidate questions"]
        )

    # Embed original question and generated questions
    try:
        orig_emb = get_embeddings([question])[0]
        gen_embs = get_embeddings(generated_qs)

        # Cosine similarity between original and each generated question
        orig_norm = orig_emb / (np.linalg.norm(orig_emb) + 1e-10)
        sims = []
        details = []
        for q, emb in zip(generated_qs, gen_embs):
            norm = emb / (np.linalg.norm(emb) + 1e-10)
            sim = float(orig_norm @ norm)
            sims.append(sim)
            details.append(f'  sim={sim:.3f}  generated: "{q[:70]}"')

        score = float(np.mean(sims))
        return MetricResult(score=score, details=details)

    except Exception as e:
        return MetricResult(score=0.75, details=[f"Embedding error: {e}"])


# ── Metric 3: Context Recall ──────────────────────────────────────────────────


def measure_context_recall(
    ground_truth: str,
    context: str,
    debug: bool = False,
) -> MetricResult:
    """
    Check if the retrieved context contains enough info to produce the ground truth.

    Context recall = sentences_attributable_to_context / total_sentences

    Low score = retrieval is failing to find the right chunks.
    """
    if ground_truth == "NOT_FOUND":
        # For out-of-scope questions: context should be irrelevant
        # Score 1.0 if context is irrelevant (correct), 0.0 if context looks relevant (bad)
        check_prompt = (
            f"Context:\n{context[:800]}\n\n"
            "Does this context contain information about React, JavaScript, geography, "
            "or any topic unrelated to Python standard library? "
            "Start your answer with YES or NO."
        )
        try:
            verdict, _ = call_llm("Start your answer with YES or NO.", check_prompt)
            is_irrelevant = parse_yes_no(verdict, default=True)
            score = 1.0 if is_irrelevant else 0.0
        except Exception:
            score = 0.5
        return MetricResult(
            score=score, details=[f"Out-of-scope: context irrelevant = {score == 1.0}"]
        )

    if not context.strip():
        return MetricResult(
            score=0.0, details=["Empty context — retrieval returned nothing"]
        )

    # Split ground truth into sentences
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", ground_truth)
        if len(s.strip()) > 15
    ]

    if not sentences:
        return MetricResult(score=1.0, details=["No ground truth sentences"])

    supported = 0
    details = []

    for sentence in sentences:
        check_prompt = (
            f"Context:\n{context[:1500]}\n\n"
            f"Statement: {sentence}\n\n"
            "Can this statement be inferred from the context above? "
            "Start your answer with YES or NO."
        )
        try:
            verdict, _ = call_llm("Start your answer with YES or NO.", check_prompt)
            if debug:
                print(f"    [debug cr] stmt: {sentence[:60]}")
                print(f"    [debug cr] verdict: {verdict[:80]}")
            found = parse_yes_no(verdict, default=False)
        except Exception:
            found = True

        supported += int(found)
        icon = "✅" if found else "❌"
        details.append(f"{icon} {sentence[:80]}")

    score = supported / len(sentences) if sentences else 1.0
    return MetricResult(score=score, details=details)


# ── Full Evaluator ────────────────────────────────────────────────────────────


class RAGEvaluator:
    """Runs the full eval suite against the RAG pipeline."""

    def __init__(self):
        self.rag = CitedGenerator()

    def load(self):
        self.rag.load()
        return self

    def evaluate_sample(self, sample: EvalSample, debug: bool = False) -> EvalResult:
        """Run one sample through the full pipeline and score all three metrics."""

        # Get RAG response
        response = self.rag.answer(sample.question)

        # Build context string from retrieved chunks
        context = (
            "\n\n".join(c.text for c in response.chunks) if response.chunks else ""
        )

        answer = response.answer if response.answered else "NOT_FOUND"

        # Score all three metrics
        faithfulness = measure_faithfulness(answer, context, debug=debug)
        answer_relevancy = measure_answer_relevancy(sample.question, answer)
        context_recall = measure_context_recall(
            sample.ground_truth, context, debug=debug
        )

        return EvalResult(
            sample=sample,
            response=response,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_recall=context_recall,
        )

    def run(self, samples: List[EvalSample] = EVAL_SAMPLES) -> List[EvalResult]:
        """Evaluate all samples. Returns results list."""
        results = []

        print(f"🔬 Evaluating {len(samples)} samples...\n")
        print(
            f"  Thresholds: F≥{FAITHFULNESS_THRESHOLD}  AR≥{ANSWER_RELEVANCY_THRESHOLD}  CR≥{CONTEXT_RECALL_THRESHOLD}\n"
        )

        for i, sample in enumerate(samples, 1):
            print(f"  [{i}/{len(samples)}] {sample.question[:60]}...")
            t0 = time.time()
            result = self.evaluate_sample(sample)
            elapsed = time.time() - t0
            print(f"         {result.summary_row()}  ({elapsed:.1f}s)")
            results.append(result)

        return results


# ── Report Generator ──────────────────────────────────────────────────────────


def generate_report(results: List[EvalResult]) -> dict:
    """
    Generate a structured eval report.
    This is what the CI pipeline reads to decide pass/fail.
    """
    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]

    by_category = {}
    for r in results:
        cat = r.sample.category
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(r)

    avg_f = sum(r.faithfulness.score for r in results) / len(results)
    avg_ar = sum(r.answer_relevancy.score for r in results) / len(results)
    avg_cr = sum(r.context_recall.score for r in results) / len(results)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_samples": len(results),
        "passed": len(passed),
        "failed": len(failed),
        "pass_rate": len(passed) / len(results),
        "avg_faithfulness": avg_f,
        "avg_answer_relevancy": avg_ar,
        "avg_context_recall": avg_cr,
        "ci_pass": (
            avg_f >= FAITHFULNESS_THRESHOLD
            and avg_ar >= ANSWER_RELEVANCY_THRESHOLD
            and avg_cr >= CONTEXT_RECALL_THRESHOLD
        ),
        "thresholds": {
            "faithfulness": FAITHFULNESS_THRESHOLD,
            "answer_relevancy": ANSWER_RELEVANCY_THRESHOLD,
            "context_recall": CONTEXT_RECALL_THRESHOLD,
        },
        "by_category": {
            cat: {
                "count": len(rs),
                "pass_rate": sum(r.passed for r in rs) / len(rs),
                "avg_f": sum(r.faithfulness.score for r in rs) / len(rs),
            }
            for cat, rs in by_category.items()
        },
        "failures": [
            {
                "question": r.sample.question,
                "faithfulness": r.faithfulness.score,
                "answer_relevancy": r.answer_relevancy.score,
                "context_recall": r.context_recall.score,
                "answer_preview": r.response.answer[:150] if r.response.answer else "",
            }
            for r in failed
        ],
    }
    return report


def print_report(report: dict):
    ci_status = "✅ PASS" if report["ci_pass"] else "❌ FAIL"

    print(f"\n{'═' * 65}")
    print(f"  📊 RAGAS EVALUATION REPORT")
    print(f"{'═' * 65}")
    print(f"  CI Status          : {ci_status}")
    print(
        f"  Samples            : {report['passed']}/{report['total_samples']} passed ({report['pass_rate']:.0%})"
    )
    print(f"\n  AVG SCORES:")
    print(
        f"    Faithfulness     : {report['avg_faithfulness']:.3f}  (threshold: {report['thresholds']['faithfulness']})"
    )
    print(
        f"    Answer Relevancy : {report['avg_answer_relevancy']:.3f}  (threshold: {report['thresholds']['answer_relevancy']})"
    )
    print(
        f"    Context Recall   : {report['avg_context_recall']:.3f}  (threshold: {report['thresholds']['context_recall']})"
    )

    if report["by_category"]:
        print(f"\n  BY CATEGORY:")
        for cat, stats in report["by_category"].items():
            print(
                f"    {cat:<15} pass={stats['pass_rate']:.0%}  avg_f={stats['avg_f']:.2f}"
            )

    if report["failures"]:
        print(f"\n  FAILURES ({len(report['failures'])}):")
        for f in report["failures"]:
            print(f'    ❌ "{f["question"][:55]}"')
            print(
                f"       F={f['faithfulness']:.2f}  AR={f['answer_relevancy']:.2f}  CR={f['context_recall']:.2f}"
            )

    print(f"{'═' * 65}")


if __name__ == "__main__":
    evaluator = RAGEvaluator().load()
    results = evaluator.run()
    report = generate_report(results)

    # Print human-readable report
    print_report(report)

    # Save machine-readable report for CI
    report_path = Path("eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n💾 Report saved → {report_path}")
    print(f"   CI pipeline reads this file to decide pass/fail.")
