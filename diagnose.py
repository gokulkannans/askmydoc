"""
diagnose.py — Run this from your project root to find the problem.

Usage:
    cd /Users/gokul/Documents/Playground/AskMyDoc
    python diagnose.py
"""

import sys
import pickle
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
print(f"\n{'=' * 60}")
print(f"  RAG Pipeline Diagnostics")
print(f"{'=' * 60}")
print(f"\n📁 Project root: {ROOT}\n")

# ── 1. Find ALL bm25.pkl files on disk ────────────────────────────────────────
print("🔍 Searching for bm25.pkl everywhere under project root...")
found = list(ROOT.rglob("bm25.pkl"))
if found:
    for f in found:
        size = f.stat().st_size // 1024
        print(f"   ✅ FOUND: {f}  ({size} KB)")
else:
    print("   ❌ No bm25.pkl found anywhere — M2 hasn't been run yet.")
    print("      Fix: cd m2_indexing && python run_pipeline.py")

print()

# ── 2. Find ALL vector_index.pkl files ────────────────────────────────────────
print("🔍 Searching for vector_index.pkl...")
found_vec = list(ROOT.rglob("vector_index.pkl"))
if found_vec:
    for f in found_vec:
        size = f.stat().st_size // 1024
        print(f"   ✅ FOUND: {f}  ({size} KB)")
else:
    print("   ❌ No vector_index.pkl found — M2 hasn't been run yet.")

print()

# ── 3. Show where bm25_index.py currently looks ───────────────────────────────
print("🔍 Where does bm25_index.py currently look for indexes?")
bm25_file = ROOT / "m2_indexing" / "bm25_index.py"
if bm25_file.exists():
    src = bm25_file.read_text()
    for line in src.splitlines():
        if "INDEX_DIR" in line and "=" in line:
            print(f"   Code says: {line.strip()}")
    # Try to evaluate where it actually resolves to
    if "_HERE" in src:
        actual = ROOT / "m2_indexing" / "data" / "indexes"
        print(f"   Resolves to: {actual}")
        print(f"   Exists? {'✅ YES' if actual.exists() else '❌ NO'}")
    else:
        import os

        guessed = ROOT / "data" / "indexes"
        print(
            f"   Uses relative path — resolves from cwd to: {Path.cwd() / 'data' / 'indexes'}"
        )
        print(
            f"   Exists? {'✅ YES' if (Path.cwd() / 'data' / 'indexes').exists() else '❌ NO'}"
        )
else:
    print("   ❌ m2_indexing/bm25_index.py not found")

print()

# ── 4. Show chunks.jsonl location ─────────────────────────────────────────────
print("🔍 Searching for chunks.jsonl...")
found_chunks = list(ROOT.rglob("chunks.jsonl"))
if found_chunks:
    for f in found_chunks:
        lines = sum(1 for _ in open(f))
        print(f"   ✅ FOUND: {f}  ({lines} chunks)")
else:
    print("   ❌ No chunks.jsonl — M1 hasn't been run yet.")
    print("      Fix: cd m1_ingest && python run_pipeline.py")

print()

# ── 5. Summary & fix ──────────────────────────────────────────────────────────
print("=" * 60)
print("  RECOMMENDED FIX")
print("=" * 60)

if found:
    index_dir = found[0].parent
    print(f"""
  Indexes exist at: {index_dir}

  Add these two lines at the TOP of your bm25_index.py
  (replacing any existing INDEX_DIR line):

    _HERE     = Path(__file__).parent.resolve()
    INDEX_DIR = _HERE / "data" / "indexes"

  And the same in vector_index.py.

  Or just re-download the fixed files from the chat.
""")
else:
    print(f"""
  No indexes found. Build them first:

    cd {ROOT / "m2_indexing"}
    python run_pipeline.py
""")
