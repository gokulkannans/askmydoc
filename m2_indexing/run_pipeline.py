"""
M2 - run_pipeline.py
=====================
Builds both indexes from M1's chunks.jsonl output.

Usage:
  python run_pipeline.py

Prerequisites:
  - M1 must have been run first (data/chunks/chunks.jsonl must exist)
  - Uses FREE local embeddings by default (sentence-transformers)
  - No API key needed!

pip install rank-bm25 sentence-transformers numpy
"""

from pathlib import Path
from bm25_index import build_bm25_index
from vector_index import VectorIndex


def main():
    print("=" * 60)
    print("  RAG Ask-My-Docs  |  M2: Indexing Pipeline")
    print("=" * 60)

    # Check M1 output exists
    chunks_path = Path("../data/chunks/chunks.jsonl")
    if not chunks_path.exists():
        print("\n❌ data/chunks/chunks.jsonl not found!")
        print("   Please run M1 first:  cd ../m1_ingest && python run_pipeline.py")
        return

    line_count = sum(1 for _ in open(chunks_path))
    print(f"\n📦 Found {line_count} chunks from M1\n")

    # ── Step 1: Build BM25 ────────────────────────────────────────
    print("STEP 1 — Build BM25 Index (keyword search)")
    print("-" * 40)
    bm25, chunks, corpus = build_bm25_index()
    print()

    # ── Step 2: Build Vector Index ────────────────────────────────
    print("STEP 2 — Build Vector Index (semantic search)")
    print("-" * 40)
    vec_index = VectorIndex()
    vec_index.build()
    print()

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ M2 COMPLETE")
    print("=" * 60)
    print(f"  BM25 index    → data/indexes/bm25.pkl")
    print(f"  Vector index  → data/indexes/vector_index.pkl")
    print(f"\n  🔍 Run compare.py to see both indexes in action side by side")
    print(f"  🚀 Next up: M3 — Hybrid Retrieval with RRF")
    print("=" * 60)


if __name__ == "__main__":
    main()
