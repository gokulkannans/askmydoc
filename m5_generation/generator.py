"""
M5 - LLM Generation with Citation Enforcement
===============================================
Takes reranked chunks from M4 and generates a grounded,
cited answer using an LLM.

🧠 THE THREE LAWS OF CITATION ENFORCEMENT:

  LAW 1 — GROUNDING
    The LLM must only use information from the provided chunks.
    It cannot use its own training knowledge to answer.
    If it can't answer from the chunks → it must say so.

  LAW 2 — CITATION
    Every factual claim must be followed by [N] referring to
    the source chunk. No claim without a citation.

  LAW 3 — TRANSPARENCY
    The response includes a SOURCES section listing every
    cited chunk with its URL so the user can verify.

HOW WE ENFORCE THESE LAWS:
  Pure prompt engineering. We give the LLM:
    - Numbered context chunks
    - Explicit instructions to cite
    - A strict output format to follow
    - A "no answer" fallback it must use

  The model choice doesn't matter much — GPT-3.5, Claude Haiku,
  Llama 3 all follow these instructions well with a good prompt.

LLM OPTIONS (all supported):
  - Ollama (free, local): llama3, mistral, gemma2
  - Anthropic Claude API: claude-haiku-4-5 (fast, cheap)
  - OpenAI: gpt-4o-mini

  Default: Ollama (free, no API key needed)
  Install: https://ollama.ai → `ollama pull llama3`
"""

import sys
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

_HERE = Path(__file__).parent.resolve()  # m5_generation/
sys.path.insert(0, str(_HERE.parent / "m2_indexing"))
sys.path.insert(0, str(_HERE.parent / "m3_retrieval"))
sys.path.insert(0, str(_HERE.parent / "m4_reranking"))

from reranker import RAGRetriever, RankedChunk

# ── LLM Config ────────────────────────────────────────────────────────────────
LLM_PROVIDER = "ollama"  # "ollama" | "anthropic" | "openai"
OLLAMA_MODEL = "gemma2:2b"  # any model you have pulled locally
ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
OPENAI_MODEL = "gpt-4o-mini"

MAX_CONTEXT_CHUNKS = 5  # how many chunks to include in the prompt
MAX_CHUNK_TOKENS = 400  # truncate long chunks to keep prompt tight


# ── Data Models ───────────────────────────────────────────────────────────────


@dataclass
class Citation:
    """A single cited source."""

    number: int
    title: str
    url: str
    module: str
    preview: str  # first 100 chars of the chunk


@dataclass
class RAGResponse:
    """
    The final structured response from the RAG pipeline.

    Keeping this as a dataclass (not just a string) is important:
    - The UI can render citations as clickable links
    - The eval pipeline (M6) can parse citations programmatically
    - You can log structured data for debugging
    """

    query: str
    answer: str  # the LLM's answer with [N] inline citations
    citations: List[Citation]  # list of cited sources
    chunks: List[RankedChunk]  # the retrieved chunks used
    answered: bool = True  # False if no relevant chunks found
    llm_model: str = ""

    def render(self) -> str:
        """Pretty-print the response for terminal display."""
        lines = [
            f"\n{'═' * 65}",
            f"  Q: {self.query}",
            f"{'─' * 65}",
        ]

        if not self.answered:
            lines.append(
                "  ⚠️  I couldn't find relevant information in the Python docs."
            )
            lines.append(f"{'═' * 65}")
            return "\n".join(lines)

        # Answer with inline citations
        lines.append(f"\n  {self.answer}\n")

        # Sources section
        if self.citations:
            lines.append(f"{'─' * 65}")
            lines.append("  SOURCES:")
            for c in self.citations:
                lines.append(f"  [{c.number}] {c.module} — {c.title}")
                lines.append(f"       {c.url}")

        lines.append(f"{'═' * 65}\n")
        return "\n".join(lines)


# ── Prompt Builder ────────────────────────────────────────────────────────────


def build_prompt(query: str, chunks: List[RankedChunk]) -> tuple[str, str]:
    """
    Build the system prompt and user message for the LLM.

    Returns (system_prompt, user_message).

    The system prompt is the KEY to citation enforcement.
    It's short, direct, and leaves no ambiguity about the rules.
    """

    # ── Build numbered context ────────────────────────────────────
    context_parts = []
    for i, chunk in enumerate(chunks[:MAX_CONTEXT_CHUNKS], start=1):
        # Truncate if too long
        text = chunk.text
        if len(text.split()) > MAX_CHUNK_TOKENS:
            text = " ".join(text.split()[:MAX_CHUNK_TOKENS]) + "..."

        context_parts.append(
            f"[{i}] SOURCE: {chunk.module_name} — {chunk.section_title}\n"
            f"URL: {chunk.url}\n"
            f"{text}"
        )

    context = "\n\n".join(context_parts)

    # ── System prompt ─────────────────────────────────────────────
    # Principles behind this prompt:
    #   - Be explicit about what IS and IS NOT allowed
    #   - Give a concrete output format example
    #   - Provide a clear fallback for when it can't answer
    #   - Keep it short — long system prompts get ignored

    system_prompt = """You are a Python documentation assistant. Answer questions using ONLY the provided source chunks.

STRICT RULES:
1. Every factual claim MUST be followed by [N] citing the source chunk number.
2. ONLY use information from the provided chunks. Do NOT use outside knowledge.
3. If the chunks don't contain enough information, respond with exactly: "NOT_FOUND"
4. Be concise and direct. No padding or filler sentences.
5. Never say "based on the provided context" or similar meta-phrases.

OUTPUT FORMAT:
Answer text with inline citations [1][2]. End with a blank line.

EXAMPLE:
The json.dumps() function converts a Python object to a JSON string [1]. 
You can use the indent parameter to pretty-print the output [1].
For custom serialization, pass a cls argument with a JSONEncoder subclass [2]."""

    # ── User message ──────────────────────────────────────────────
    user_message = f"""QUESTION: {query}

CHUNKS:
{context}

Answer the question using only the chunks above. Cite every claim with [N]."""

    return system_prompt, user_message


# ── LLM Callers ──────────────────────────────────────────────────────────────


def call_ollama(system: str, user: str, model: str = OLLAMA_MODEL) -> str:
    """
    Call a local Ollama model.
    Install: https://ollama.ai
    Pull model: ollama pull llama3
    """
    try:
        import requests
    except ImportError:
        raise ImportError("pip install requests")

    resp = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.1},  # low temp = more faithful, less creative
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def call_anthropic(system: str, user: str, model: str = ANTHROPIC_MODEL) -> str:
    """Call Anthropic Claude API."""
    try:
        import anthropic
    except ImportError:
        raise ImportError("pip install anthropic")

    import os

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user}],
        temperature=0.1,
    )
    return msg.content[0].text.strip()


def call_openai(system: str, user: str, model: str = OPENAI_MODEL) -> str:
    """Call OpenAI API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("pip install openai")

    import os

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.1,
        max_tokens=1024,
    )
    return resp.choices[0].message.content.strip()


def call_llm(system: str, user: str) -> tuple[str, str]:
    """Route to the configured LLM provider. Returns (response_text, model_name)."""
    if LLM_PROVIDER == "ollama":
        return call_ollama(system, user), OLLAMA_MODEL
    elif LLM_PROVIDER == "anthropic":
        return call_anthropic(system, user), ANTHROPIC_MODEL
    elif LLM_PROVIDER == "openai":
        return call_openai(system, user), OPENAI_MODEL
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")


# ── Citation Parser ───────────────────────────────────────────────────────────


def parse_citations(answer: str, chunks: List[RankedChunk]) -> List[Citation]:
    """
    Extract which chunk numbers were actually cited in the answer
    and build Citation objects for them.

    We only include citations that were actually used —
    don't list all 5 chunks if the LLM only cited [1] and [3].
    """
    # Find all [N] references in the answer
    cited_numbers = set(int(n) for n in re.findall(r"\[(\d+)\]", answer))

    citations = []
    for n in sorted(cited_numbers):
        idx = n - 1
        if 0 <= idx < len(chunks):
            chunk = chunks[idx]
            citations.append(
                Citation(
                    number=n,
                    title=chunk.section_title[:80],
                    url=chunk.url,
                    module=chunk.module_name,
                    preview=chunk.text[:100],
                )
            )

    return citations


# ── Main Generator ────────────────────────────────────────────────────────────


class CitedGenerator:
    """
    Wraps the full RAG pipeline:
      retrieve (M1-M4) → prompt → LLM → parse citations → RAGResponse
    """

    def __init__(self):
        self.retriever = RAGRetriever()

    def load(self):
        self.retriever.load()
        return self

    def answer(self, query: str, verbose: bool = False) -> RAGResponse:
        """
        Full pipeline: query → retrieved chunks → cited LLM answer.
        """

        # ── Stage 1: Retrieve & rerank ────────────────────────────
        chunks = self.retriever.retrieve(query, verbose=verbose)

        if not chunks:
            return RAGResponse(
                query=query,
                answer="NOT_FOUND",
                citations=[],
                chunks=[],
                answered=False,
            )

        # ── Stage 2: Build prompt ─────────────────────────────────
        system, user = build_prompt(query, chunks)

        # ── Stage 3: Call LLM ─────────────────────────────────────
        raw_answer, model_name = call_llm(system, user)

        # ── Stage 4: Check for NOT_FOUND ──────────────────────────
        if "NOT_FOUND" in raw_answer:
            return RAGResponse(
                query=query,
                answer=raw_answer,
                citations=[],
                chunks=chunks,
                answered=False,
                llm_model=model_name,
            )

        # ── Stage 5: Parse citations ──────────────────────────────
        citations = parse_citations(raw_answer, chunks)

        return RAGResponse(
            query=query,
            answer=raw_answer,
            citations=citations,
            chunks=chunks,
            answered=True,
            llm_model=model_name,
        )


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  RAG Ask-My-Docs  |  M5: Generation + Citations")
    print("=" * 65)
    print(
        f"  LLM Provider: {LLM_PROVIDER}  |  Model: {OLLAMA_MODEL if LLM_PROVIDER == 'ollama' else ANTHROPIC_MODEL}"
    )
    print()

    rag = CitedGenerator().load()

    test_queries = [
        "How do I convert a Python dictionary to a JSON string?",
        "What does the indent parameter do in json.dumps?",
        "How do I create a directory including all parent folders?",
        "What is the difference between KeyError and IndexError?",
        "How do I run an async function from synchronous code?",
        # This one should trigger NOT_FOUND (out of scope for Python docs)
        "What is the best pizza restaurant in Naples?",
    ]

    for query in test_queries:
        response = rag.answer(query)
        print(response.render())

    print("""
╔══════════════════════════════════════════════════════════╗
║  🧪 EXPERIMENTS                                         ║
║                                                          ║
║  1. Ask a question whose answer isn't in the docs.      ║
║     Does it say NOT_FOUND or hallucinate?               ║
║                                                          ║
║  2. Remove rule #2 from the system prompt               ║
║     (the "only use chunks" rule).                       ║
║     Does the LLM start mixing in outside knowledge?     ║
║                                                          ║
║  3. Change temperature from 0.1 → 0.9.                 ║
║     Do citations become less consistent?                ║
║     Does the answer get more "creative" (wrong)?        ║
║                                                          ║
║  4. Try a 2-hop question:                               ║
║     "What module should I use for working with          ║
║      file paths AND how do I list all .py files?"       ║
║     Watch how it cites two different chunks.            ║
╚══════════════════════════════════════════════════════════╝
""")
