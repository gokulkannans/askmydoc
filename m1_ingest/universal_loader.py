"""
Universal Document Loader
==========================
Loads PDF, DOCX, Markdown, TXT, and HTML files into the
same DocSection format that M1's chunker already understands.

M2 → M6 need zero changes. Only the ingestion layer changes.

🧠 ARCHITECTURE:

  Each loader follows the same contract:
    Input:  Path to a file
    Output: List[DocSection]  ← exact same model as M1 parser.py

  This is the ADAPTER PATTERN — wrap different formats behind
  a single interface so the rest of the system doesn't care
  what file type it's reading.

  Real-world analogy:
    Like a universal power adapter. Your laptop is always the
    same (M2-M6). The adapter (this file) handles country-specific
    sockets (PDF, DOCX, MD, TXT).

DEPENDENCIES:
  pip install pymupdf python-docx markdown beautifulsoup4
"""

import re
import json
import uuid
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Callable


# ── Data Model (identical to M1 parser.py) ────────────────────────────────────
@dataclass
class DocSection:
    source_file: str
    module_name: str  # repurposed as "document name" for non-Python docs
    section_id: str
    section_title: str
    text: str
    url: str  # local file path or original URL


# ── Text Cleaner ──────────────────────────────────────────────────────────────


def clean_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\x00", "", text)  # remove null bytes (common in PDFs)
    return text.strip()


def file_to_doc_name(path: Path) -> str:
    """Turn a filename into a clean module/doc name."""
    return path.stem.lower().replace(" ", "_").replace("-", "_")


# ── PDF Loader ────────────────────────────────────────────────────────────────


def load_pdf(path: Path) -> List[DocSection]:
    """
    Extract text from PDF using PyMuPDF (fitz).

    Strategy: one DocSection per page.
    Pages are natural section boundaries in most PDFs.
    For multi-column PDFs, PyMuPDF handles layout automatically.

    pip install pymupdf
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("pip install pymupdf")

    doc = fitz.open(str(path))
    doc_name = file_to_doc_name(path)
    sections = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = clean_text(text)

        if len(text) < 50:
            continue  # skip near-blank pages

        # Try to extract a title from the first line
        first_line = text.split("\n")[0].strip()[:120]
        title = first_line if len(first_line) > 5 else f"Page {page_num}"

        sections.append(
            DocSection(
                source_file=path.name,
                module_name=doc_name,
                section_id=f"page_{page_num}",
                section_title=title,
                text=text,
                url=f"file://{path.resolve()}#page={page_num}",
            )
        )

    doc.close()
    print(f"  📄 PDF  {path.name}: {len(sections)} pages extracted")
    return sections


# ── DOCX Loader ───────────────────────────────────────────────────────────────


def load_docx(path: Path) -> List[DocSection]:
    """
    Extract text from Word documents using python-docx.

    Strategy: group paragraphs by Heading styles into sections.
    Heading 1/2 → new section boundary.
    Body paragraphs → accumulated into current section.

    pip install python-docx
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("pip install python-docx")

    doc = Document(str(path))
    doc_name = file_to_doc_name(path)
    sections = []

    current_title = path.stem
    current_id = "intro"
    current_paras = []

    def flush():
        """Save accumulated paragraphs as a section."""
        text = clean_text("\n\n".join(current_paras))
        if len(text) >= 50:
            sections.append(
                DocSection(
                    source_file=path.name,
                    module_name=doc_name,
                    section_id=re.sub(r"\W+", "_", current_id.lower()),
                    section_title=current_title,
                    text=text,
                    url=f"file://{path.resolve()}",
                )
            )

    for para in doc.paragraphs:
        style = para.style.name if para.style else ""
        text = para.text.strip()
        if not text:
            continue

        if "Heading 1" in style or "Heading 2" in style:
            flush()
            current_paras = []
            current_title = text[:120]
            current_id = text[:60]
        else:
            current_paras.append(text)

    flush()  # save last section

    print(f"  📝 DOCX {path.name}: {len(sections)} sections extracted")
    return sections


# ── Markdown Loader ───────────────────────────────────────────────────────────


def load_markdown(path: Path) -> List[DocSection]:
    """
    Parse Markdown files into sections split by headings (# ## ###).

    Strategy: each heading starts a new section.
    The heading text becomes section_title and section_id.
    Body text between headings becomes the chunk content.

    No extra dependencies — pure Python regex.
    """
    doc_name = file_to_doc_name(path)
    content = path.read_text(encoding="utf-8", errors="ignore")
    sections = []

    # Split on any heading line
    heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(content))

    if not matches:
        # No headings — treat whole file as one section
        text = clean_text(re.sub(r"```.*?```", "", content, flags=re.DOTALL))
        if len(text) >= 50:
            sections.append(
                DocSection(
                    source_file=path.name,
                    module_name=doc_name,
                    section_id="full",
                    section_title=path.stem,
                    text=text,
                    url=f"file://{path.resolve()}",
                )
            )
        return sections

    # Process content before first heading
    if matches[0].start() > 0:
        pre_text = clean_text(content[: matches[0].start()])
        if len(pre_text) >= 50:
            sections.append(
                DocSection(
                    source_file=path.name,
                    module_name=doc_name,
                    section_id="intro",
                    section_title=path.stem,
                    text=pre_text,
                    url=f"file://{path.resolve()}",
                )
            )

    # Process each heading + its body
    for i, match in enumerate(matches):
        title = match.group(2).strip()
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        body = content[body_start:body_end]

        # Strip code fences for indexing (keep prose searchable)
        body_no_code = re.sub(r"```.*?```", "[code block]", body, flags=re.DOTALL)
        text = clean_text(body_no_code)

        if len(text) < 30:
            continue

        section_id = re.sub(r"\W+", "-", title.lower()).strip("-")[:60]
        sections.append(
            DocSection(
                source_file=path.name,
                module_name=doc_name,
                section_id=section_id,
                section_title=title,
                text=text,
                url=f"file://{path.resolve()}#{section_id}",
            )
        )

    print(f"  📋 MD   {path.name}: {len(sections)} sections extracted")
    return sections


# ── TXT Loader ────────────────────────────────────────────────────────────────


def load_txt(path: Path) -> List[DocSection]:
    """
    Load plain text files.

    Strategy: split on double newlines (paragraph boundaries).
    Group paragraphs into ~800 char sections to avoid tiny chunks.
    """
    doc_name = file_to_doc_name(path)
    content = path.read_text(encoding="utf-8", errors="ignore")
    content = clean_text(content)

    # Split into paragraphs
    paragraphs = [p.strip() for p in re.split(r"\n\n+", content) if len(p.strip()) > 30]

    # Group into sections of ~800 chars each
    sections = []
    current = []
    char_count = 0
    sec_index = 0

    for para in paragraphs:
        current.append(para)
        char_count += len(para)

        if char_count >= 800:
            text = "\n\n".join(current)
            title = current[0][:80] if current else f"Section {sec_index + 1}"
            sections.append(
                DocSection(
                    source_file=path.name,
                    module_name=doc_name,
                    section_id=f"section_{sec_index}",
                    section_title=title,
                    text=text,
                    url=f"file://{path.resolve()}",
                )
            )
            current = []
            char_count = 0
            sec_index += 1

    # Flush remainder
    if current:
        text = "\n\n".join(current)
        title = current[0][:80] if current else f"Section {sec_index + 1}"
        sections.append(
            DocSection(
                source_file=path.name,
                module_name=doc_name,
                section_id=f"section_{sec_index}",
                section_title=title,
                text=text,
                url=f"file://{path.resolve()}",
            )
        )

    print(f"  📃 TXT  {path.name}: {len(sections)} sections extracted")
    return sections


# ── HTML Loader ───────────────────────────────────────────────────────────────


def load_html(path: Path) -> List[DocSection]:
    """Re-uses the same logic as M1 parser.py for local HTML files."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("pip install beautifulsoup4")

    doc_name = file_to_doc_name(path)
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    sections = []

    for sec in soup.find_all("section"):
        sec_id = sec.get("id", "")
        title_tag = sec.find(["h1", "h2", "h3", "h4"])
        title = title_tag.get_text(strip=True) if title_tag else sec_id

        paragraphs = []
        for child in sec.children:
            if hasattr(child, "name"):
                if child.name == "section":
                    continue
                if child.name in ["p", "dd", "blockquote", "li"]:
                    paragraphs.append(child.get_text(" ", strip=True))

        text = clean_text("\n\n".join(paragraphs))
        if len(text) < 60:
            continue

        sections.append(
            DocSection(
                source_file=path.name,
                module_name=doc_name,
                section_id=sec_id,
                section_title=title,
                text=text,
                url=f"file://{path.resolve()}#{sec_id}",
            )
        )

    print(f"  🌐 HTML {path.name}: {len(sections)} sections extracted")
    return sections


# ── Router ────────────────────────────────────────────────────────────────────

LOADERS: dict[str, Callable] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".doc": load_docx,
    ".md": load_markdown,
    ".txt": load_txt,
    ".html": load_html,
    ".htm": load_html,
}


def load_file(path: Path) -> List[DocSection]:
    """Route a file to the correct loader based on extension."""
    ext = path.suffix.lower()
    loader = LOADERS.get(ext)

    if loader is None:
        print(f"  ⚠️  Skipping unsupported file type: {path.name} ({ext})")
        return []

    try:
        return loader(path)
    except Exception as e:
        print(f"  ❌ Failed to load {path.name}: {e}")
        return []


def load_folder(folder: Path) -> List[DocSection]:
    """Load all supported documents from a folder (non-recursive)."""
    files = [
        f
        for f in sorted(folder.iterdir())
        if f.is_file() and f.suffix.lower() in LOADERS
    ]
    all_secs = []

    print(f"\n📂 Loading {len(files)} files from {folder}/\n")
    for f in files:
        secs = load_file(f)
        all_secs.extend(secs)

    print(f"\n✅ Total sections loaded: {len(all_secs)}")
    return all_secs


def load_files(paths: List[Path]) -> List[DocSection]:
    """Load a specific list of files."""
    all_secs = []
    for p in paths:
        secs = load_file(p)
        all_secs.extend(secs)
    return all_secs


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        if target.is_dir():
            sections = load_folder(target)
        else:
            sections = load_file(target)

        print(f"\n── Sample section ──")
        if sections:
            s = sections[0]
            print(f"  doc   : {s.module_name}")
            print(f"  title : {s.section_title}")
            print(f"  text  : {s.text[:300]}")
    else:
        print("Usage: python universal_loader.py <file_or_folder>")
