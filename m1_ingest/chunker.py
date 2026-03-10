"""
M1 - Step 3: Smart Chunker
============================
Splits parsed sections into retrieval-ready chunks with overlap & metadata.

🧠 THE KEY INSIGHT:
  Chunks are the atomic unit of your RAG system.
  Every design decision here directly affects answer quality.

THREE CHUNKING STRATEGIES (we implement all three so you can compare):

  1. FIXED-SIZE   → Split every N tokens, with overlap
                    ✅ Simple, predictable size
                    ❌ Breaks mid-concept

  2. RECURSIVE    → Try to split on paragraphs → sentences → words
                    ✅ Respects natural language boundaries
                    ❌ Variable chunk sizes

  3. SEMANTIC     → Split when topic shifts (embedding similarity drops)
                    ✅ Best semantic coherence
                    ❌ Slower, needs embeddings

  👉 We use RECURSIVE for M1 (best balance),
     but you can swap strategy via the CHUNK_STRATEGY config.

Real-world analogy:
  Imagine photocopying pages from a textbook for students.
  - Too large a copy: students can't find the answer quickly
  - Too small a copy: answer is cut off, missing context
  - Overlap: last paragraph of page N repeated at top of page N+1
             so you never lose context at the boundary
"""

import json
import uuid
import tiktoken
from pathlib import Path
from dataclasses import dataclass, asdict, field
from langchain_text_splitters import RecursiveCharacterTextSplitter

PARSED_DIR = Path("data/parsed")
CHUNKS_DIR = Path("data/chunks")

# ── Chunking Config ───────────────────────────────────────────────────────────
CHUNK_SIZE = 400  # tokens per chunk  (sweet spot: 300-512 for retrieval)
CHUNK_OVERLAP = 80  # overlap tokens    (20% of chunk size is a good rule)
ENCODING_NAME = "cl100k_base"  # matches GPT-4 / text-embedding-3 tokenizer


# ── Data Model ────────────────────────────────────────────────────────────────
@dataclass
class Chunk:
    """
    One retrieval unit — what gets stored in your vector DB and BM25 index.

    Metadata is crucial: it lets you filter, cite, and debug retrievals.
    Think of it as the "card catalog entry" attached to each piece of text.
    """

    chunk_id: str  # globally unique ID (UUID4)
    text: str  # the actual text sent to embeddings / LLM
    token_count: int  # so we never exceed context limits

    # ── Provenance (where did this come from?) ────────────────────────────
    source_file: str  # original HTML file name
    module_name: str  # e.g. "json", "pathlib"
    section_id: str  # e.g. "json.dumps"
    section_title: str  # human-readable section name
    url: str  # clickable source URL for citations

    # ── Position (where in the section is this chunk?) ───────────────────
    chunk_index: int  # 0-based index within its section
    total_chunks: int  # total chunks from this section


# ── Tokenizer ────────────────────────────────────────────────────────────────
enc = tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


# ── Chunking Strategies ──────────────────────────────────────────────────────


def chunk_fixed_size(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """
    Strategy 1: Fixed token-size chunks with overlap.
    Fast and deterministic. Good baseline.
    """
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(enc.decode(chunk_tokens))
        start += size - overlap
    return chunks


def chunk_recursive(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """
    Strategy 2: Recursive character splitting (our default).
    Tries to split on: paragraphs → newlines → sentences → words → chars

    LangChain's RecursiveCharacterTextSplitter uses char counts internally,
    so we convert token targets to approximate char targets (1 token ≈ 4 chars).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size * 4,  # tokens → approx chars
        chunk_overlap=overlap * 4,
        length_function=len,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )
    return splitter.split_text(text)


# ── Main Chunker ──────────────────────────────────────────────────────────────


def chunk_sections(
    sections_path: Path = PARSED_DIR / "sections.jsonl",
    strategy: str = "recursive",  # "fixed" | "recursive"
) -> list[Chunk]:
    """
    Load all parsed sections → apply chunking → return list of Chunk objects.
    """
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    chunk_fn = chunk_recursive if strategy == "recursive" else chunk_fixed_size

    all_chunks: list[Chunk] = []
    section_count = 0

    print(
        f"✂️  Chunking with strategy='{strategy}', size={CHUNK_SIZE} tokens, overlap={CHUNK_OVERLAP}\n"
    )

    with open(sections_path, encoding="utf-8") as f:
        for line in f:
            sec = json.loads(line.strip())
            section_count += 1

            raw_chunks = chunk_fn(sec["text"])

            for i, chunk_text in enumerate(raw_chunks):
                chunk_text = chunk_text.strip()
                if not chunk_text or count_tokens(chunk_text) < 20:
                    continue  # skip near-empty fragments

                chunk = Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=chunk_text,
                    token_count=count_tokens(chunk_text),
                    source_file=sec["source_file"],
                    module_name=sec["module_name"],
                    section_id=sec["section_id"],
                    section_title=sec["section_title"],
                    url=sec["url"],
                    chunk_index=i,
                    total_chunks=len(raw_chunks),
                )
                all_chunks.append(chunk)

    # ── Save as JSONL ─────────────────────────────────────────────────────
    out_path = CHUNKS_DIR / "chunks.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    # ── Stats ─────────────────────────────────────────────────────────────
    token_counts = [c.token_count for c in all_chunks]
    print(f"  Sections processed : {section_count}")
    print(f"  Total chunks       : {len(all_chunks)}")
    print(f"  Avg tokens/chunk   : {sum(token_counts) / len(token_counts):.0f}")
    print(f"  Min tokens         : {min(token_counts)}")
    print(f"  Max tokens         : {max(token_counts)}")
    print(f"\n✅ Chunks saved → {out_path}")

    return all_chunks


# ── Visual Debugger ───────────────────────────────────────────────────────────


def inspect_chunk(chunk: Chunk):
    """Pretty-print a single chunk for debugging."""
    print("\n" + "═" * 60)
    print(f"  chunk_id    : {chunk.chunk_id[:8]}...")
    print(f"  module      : {chunk.module_name}")
    print(f"  section     : {chunk.section_title[:60]}")
    print(f"  url         : {chunk.url}")
    print(f"  tokens      : {chunk.token_count}")
    print(f"  position    : {chunk.chunk_index + 1} of {chunk.total_chunks}")
    print(f"  ── text ─────────────────────────────────────")
    print(f"  {chunk.text[:400]}")
    print("═" * 60)


if __name__ == "__main__":
    chunks = chunk_sections(strategy="recursive")

    # 🔬 Experiment: inspect a few chunks to feel the quality
    print("\n🔬 Sample chunks from the dataset:\n")
    import random

    for sample in random.sample(chunks, min(3, len(chunks))):
        inspect_chunk(sample)

    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🧪 EXPERIMENT: Try changing CHUNK_SIZE to 200 vs 800
   and re-running. Notice how the avg token count and 
   number of chunks changes. Smaller = more precise but
   more chunks to search. Larger = more context but 
   harder to retrieve precisely.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
