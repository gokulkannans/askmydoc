"""
M1 - run_pipeline.py
=====================
Runs the full M1 pipeline in order:
  1. Download Python docs
  2. Parse HTML → sections
  3. Chunk sections → retrieval-ready chunks

Usage:
  python run_pipeline.py

Output:
  data/raw_html/    ← downloaded HTML files
  data/parsed/      ← sections.jsonl
  data/chunks/      ← chunks.jsonl  ← this feeds M2 (indexing)
"""

from downloader import download_docs
from parser import parse_all
from chunker import chunk_sections, inspect_chunk
import random


def main():
    print("=" * 60)
    print("  RAG Ask-My-Docs  |  M1: Ingestion Pipeline")
    print("=" * 60 + "\n")

    # ── Step 1: Download ──────────────────────────────────────────
    print("STEP 1 — Download Python Docs")
    print("-" * 40)
    paths = download_docs()
    print()

    # ── Step 2: Parse ─────────────────────────────────────────────
    print("STEP 2 — Parse HTML → Sections")
    print("-" * 40)
    sections = parse_all()
    print()

    # ── Step 3: Chunk ─────────────────────────────────────────────
    print("STEP 3 — Chunk Sections → Retrieval Units")
    print("-" * 40)
    chunks = chunk_sections(strategy="recursive")
    print()

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ M1 COMPLETE — Pipeline Summary")
    print("=" * 60)
    print(f"  HTML files downloaded : {len(paths)}")
    print(f"  Sections extracted    : {len(sections)}")
    print(f"  Chunks created        : {len(chunks)}")
    print(f"\n  📁 data/chunks/chunks.jsonl  ← input for M2")
    print("=" * 60)

    # ── Sanity check: show 2 random chunks ────────────────────────
    print("\n🔬 Random chunk samples from your corpus:\n")
    for chunk in random.sample(chunks, min(2, len(chunks))):
        inspect_chunk(chunk)

    print("\n🚀 Next up: M2 — BM25 + Vector Indexing")


if __name__ == "__main__":
    main()
