"""
ingest.py — Universal Ingestion Pipeline
==========================================
Drop any supported files into docs/ folder → run this → indexes rebuilt.

Supports: PDF, DOCX, MD, TXT, HTML

Usage:
    # Ingest everything in docs/ folder
    python ingest.py

    # Ingest a specific file
    python ingest.py path/to/file.pdf

    # Ingest a specific folder
    python ingest.py path/to/folder/

    # Watch docs/ folder and auto-reindex on changes
    python ingest.py --watch
"""

import sys
import json
import time
import shutil
import argparse
from pathlib import Path

_HERE = Path(__file__).parent.resolve()
_ROOT = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_ROOT / "m2_indexing"))

from universal_loader import load_folder, load_file, load_files, LOADERS
from chunker import chunk_sections, CHUNKS_DIR

# ── Config ────────────────────────────────────────────────────────────────────
DOCS_DIR = _ROOT / "docs"  # drop your files here
PARSED_DIR = _ROOT / "data/parsed"
CHUNKS_FILE = _ROOT / "data/chunks/chunks.jsonl"


# ── Helpers ───────────────────────────────────────────────────────────────────


def save_sections(sections, out_path: Path):
    """Save DocSection list to JSONL (same format as M1 parser.py output)."""
    from dataclasses import asdict

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for sec in sections:
            f.write(json.dumps(asdict(sec), ensure_ascii=False) + "\n")
    print(f"  💾 Saved {len(sections)} sections → {out_path}")


def rebuild_indexes():
    """Rebuild BM25 and vector indexes from current chunks.jsonl."""
    print("\n🔄 Rebuilding indexes...")
    from bm25_index import build_bm25_index
    from vector_index import VectorIndex

    build_bm25_index(chunks_path=CHUNKS_FILE)
    VectorIndex().build(chunks_path=CHUNKS_FILE)
    print("✅ Indexes rebuilt\n")


# ── Full Ingest Pipeline ──────────────────────────────────────────────────────


def run_ingest(sources: list[Path], rebuild: bool = True):
    """
    Full pipeline:
      Load files → extract sections → chunk → save → rebuild indexes

    Args:
      sources: list of file or folder Paths to ingest
      rebuild: whether to rebuild BM25 + vector indexes after chunking
    """
    print(f"\n{'=' * 60}")
    print(f"  Universal Ingestion Pipeline")
    print(f"{'=' * 60}\n")

    # ── Step 1: Load all documents ────────────────────────────────
    all_sections = []
    for source in sources:
        if source.is_dir():
            secs = load_folder(source)
        elif source.is_file():
            secs = load_file(source)
        else:
            print(f"  ⚠️  Not found: {source}")
            continue
        all_sections.extend(secs)

    if not all_sections:
        print("❌ No sections extracted. Check your files.")
        return

    print(f"\n📊 Total sections: {len(all_sections)}")

    # ── Step 2: Save sections.jsonl ───────────────────────────────
    sections_path = PARSED_DIR / "sections.jsonl"
    save_sections(all_sections, sections_path)

    # ── Step 3: Chunk ─────────────────────────────────────────────
    print("\n✂️  Chunking sections...")
    chunks = chunk_sections(sections_path=sections_path, strategy="recursive")

    # ── Step 4: Rebuild indexes ───────────────────────────────────
    if rebuild:
        rebuild_indexes()

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  ✅ Ingestion Complete")
    print(f"{'=' * 60}")
    print(f"  Documents     : {len(set(s.source_file for s in all_sections))}")
    print(f"  Sections      : {len(all_sections)}")
    print(f"  Chunks        : {len(chunks)}")
    print(f"  Ready to query via: streamlit run ui/app.py")
    print(f"{'=' * 60}\n")

    return chunks


# ── Folder Watcher ────────────────────────────────────────────────────────────


def watch_folder(folder: Path, poll_interval: int = 5):
    """
    Watch a folder for new/changed files and re-ingest automatically.

    Uses polling (checks every N seconds) — no extra dependencies needed.
    For production use watchdog library for event-based watching.

    Real-world analogy:
      Like a mail room that checks the inbox every 5 seconds.
      New document arrives → triggers full re-index.
    """
    print(f"\n👁  Watching {folder}/ for changes (Ctrl+C to stop)\n")
    folder.mkdir(parents=True, exist_ok=True)

    def get_snapshot(d: Path) -> dict:
        """File name → last modified time."""
        return {
            f.name: f.stat().st_mtime
            for f in d.iterdir()
            if f.is_file() and f.suffix.lower() in LOADERS
        }

    last_snapshot = get_snapshot(folder)
    print(f"  Current files: {list(last_snapshot.keys()) or '(none)'}\n")

    while True:
        time.sleep(poll_interval)
        current = get_snapshot(folder)

        new_files = set(current) - set(last_snapshot)
        changed_files = {
            f for f in current if f in last_snapshot and current[f] != last_snapshot[f]
        }
        removed_files = set(last_snapshot) - set(current)

        if new_files or changed_files or removed_files:
            if new_files:
                print(f"  ➕ New files    : {new_files}")
            if changed_files:
                print(f"  ✏️  Changed files: {changed_files}")
            if removed_files:
                print(f"  ➖ Removed files: {removed_files}")

            print(f"\n  Re-ingesting all {len(current)} files...")
            run_ingest([folder])
            last_snapshot = current
        else:
            print(f"  ✓ No changes  [{time.strftime('%H:%M:%S')}]", end="\r")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal RAG ingestion pipeline")
    parser.add_argument(
        "paths", nargs="*", help="Files or folders to ingest (default: docs/ folder)"
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Watch docs/ folder and auto-reindex on changes",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Skip index rebuild (just chunk and save)",
    )
    args = parser.parse_args()

    if args.watch:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        watch_folder(DOCS_DIR)

    else:
        if args.paths:
            sources = [Path(p) for p in args.paths]
        else:
            DOCS_DIR.mkdir(parents=True, exist_ok=True)
            if not any(DOCS_DIR.iterdir()):
                print(f"\n📂 docs/ folder is empty.")
                print(f"   Drop your PDF, DOCX, MD, or TXT files into:")
                print(f"   {DOCS_DIR}/")
                print(f"   Then run: python m1_ingest/ingest.py\n")
                sys.exit(0)
            sources = [DOCS_DIR]

        run_ingest(sources, rebuild=not args.no_rebuild)
