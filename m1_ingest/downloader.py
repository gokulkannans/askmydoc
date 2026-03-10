"""
M1 - Step 1: Python Docs Downloader
====================================
Downloads Python 3.12 documentation pages from docs.python.org
and saves raw HTML locally for parsing.

Real-world analogy: Think of this as a librarian fetching books
from a shelf before a reader can search through them.
"""

import os
import time
import requests
from pathlib import Path
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
BASE_URL = "https://docs.python.org/3/"
START_PAGES = [
    "library/functions.html",  # Built-in functions
    "library/stdtypes.html",  # Standard types
    "library/exceptions.html",  # Exceptions
    "library/pathlib.html",  # pathlib
    "library/os.html",  # os module
    "library/json.html",  # json module
    "library/itertools.html",  # itertools
    "library/collections.html",  # collections
    "library/asyncio.html",  # asyncio
    "library/dataclasses.html",  # dataclasses
]
RAW_HTML_DIR = Path("data/raw_html")
DELAY_SECS = 0.5  # be polite to docs.python.org


# ── Downloader ────────────────────────────────────────────────────────────────
def download_page(url: str, save_path: Path) -> bool:
    """Fetch a single page and save it as HTML."""
    try:
        resp = requests.get(
            url, timeout=15, headers={"User-Agent": "RAG-Learning-Project/1.0"}
        )
        resp.raise_for_status()
        save_path.write_text(resp.text, encoding="utf-8")
        return True
    except Exception as e:
        print(f"  ⚠️  Failed to download {url}: {e}")
        return False


def download_docs(pages: list[str] = START_PAGES) -> list[Path]:
    """Download a list of Python doc pages. Returns paths to saved files."""
    RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    print(f"📥 Downloading {len(pages)} Python doc pages...\n")
    for page in tqdm(pages, desc="Downloading"):
        url = urljoin(BASE_URL, page)
        filename = page.replace("/", "_")  # e.g. "library_json.html"
        save_path = RAW_HTML_DIR / filename

        if save_path.exists():
            print(f"  ✓ Already exists: {filename}")
            saved_paths.append(save_path)
            continue

        success = download_page(url, save_path)
        if success:
            saved_paths.append(save_path)
            print(f"  ✓ Saved: {filename}  ({save_path.stat().st_size // 1024} KB)")
        time.sleep(DELAY_SECS)

    print(f"\n✅ Downloaded {len(saved_paths)}/{len(pages)} pages → {RAW_HTML_DIR}/")
    return saved_paths


if __name__ == "__main__":
    paths = download_docs()
    print(f"\nNext step → run parser.py to extract clean text from these HTML files.")
