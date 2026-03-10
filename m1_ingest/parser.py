"""
M1 - Step 2: HTML Parser & Cleaner
=====================================
Parses raw Python docs HTML → clean structured text sections.

Real-world analogy: Like a human reading a book and highlighting
just the important paragraphs, ignoring headers/footers/nav menus.

Key idea: We preserve SECTION STRUCTURE because it becomes metadata
that helps retrieval later ("this chunk is from the json.dumps section").
"""

import json
import re
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Tag
from dataclasses import dataclass, asdict

RAW_HTML_DIR = Path("data/raw_html")
PARSED_DIR = Path("data/parsed")


# ── Data Model ────────────────────────────────────────────────────────────────
@dataclass
class DocSection:
    """One logical section of a Python doc page."""

    source_file: str  # e.g. "library_json.html"
    module_name: str  # e.g. "json"
    section_id: str  # e.g. "json.dumps"
    section_title: str  # e.g. "json.dumps(obj, ...)"
    text: str  # clean paragraph text
    url: str  # canonical URL with anchor


# ── Parser ────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Strip extra whitespace, normalize unicode, remove noise."""
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse 3+ newlines → 2
    text = re.sub(r"[ \t]+", " ", text)  # collapse spaces/tabs
    text = text.strip()
    return text


def extract_module_name(filename: str) -> str:
    """library_json.html → json"""
    name = filename.replace("library_", "").replace(".html", "")
    return name


def parse_html_file(html_path: Path) -> list[DocSection]:
    """
    Parse a Python docs HTML file into a list of DocSections.

    Strategy:
      - Find all <section> or <dl> (definition list) blocks
      - Each dt/dd pair = one concept (function, class, method)
      - Extract id attribute as section_id for the URL anchor
    """
    html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    filename = html_path.name
    module = extract_module_name(filename)

    # Build canonical base URL from filename
    url_path = filename.replace("_", "/", 1)  # library_json.html → library/json.html
    base_url = f"https://docs.python.org/3/{url_path}"

    sections: list[DocSection] = []

    # ── Strategy A: Parse <section> tags (newer Python docs structure) ─────
    for sec in soup.find_all("section"):
        sec_id = sec.get("id", "")
        sec_title_tag = sec.find(["h1", "h2", "h3", "h4"])
        sec_title = sec_title_tag.get_text(strip=True) if sec_title_tag else sec_id

        # Grab all paragraph text in this section (exclude nested sub-sections)
        paragraphs = []
        for child in sec.children:
            if isinstance(child, Tag):
                if child.name == "section":
                    continue  # handled separately in its own iteration
                if child.name in ["p", "dd", "blockquote", "li"]:
                    paragraphs.append(child.get_text(" ", strip=True))
                elif child.name == "dl":
                    # definition lists: method signatures + descriptions
                    for dd in child.find_all("dd"):
                        paragraphs.append(dd.get_text(" ", strip=True))

        text = clean_text("\n\n".join(paragraphs))
        if len(text) < 60:  # skip near-empty sections
            continue

        sections.append(
            DocSection(
                source_file=filename,
                module_name=module,
                section_id=sec_id,
                section_title=sec_title,
                text=text,
                url=f"{base_url}#{sec_id}" if sec_id else base_url,
            )
        )

    # ── Strategy B: Fallback — parse <dl> definition lists directly ────────
    if not sections:
        for dl in soup.find_all("dl"):
            dt = dl.find("dt")
            dd = dl.find("dd")
            if not dt or not dd:
                continue
            sec_id = dt.get("id", "")
            sec_title = dt.get_text(" ", strip=True)[:120]
            text = clean_text(dd.get_text(" ", strip=True))
            if len(text) < 60:
                continue
            sections.append(
                DocSection(
                    source_file=filename,
                    module_name=module,
                    section_id=sec_id,
                    section_title=sec_title,
                    text=text,
                    url=f"{base_url}#{sec_id}" if sec_id else base_url,
                )
            )

    return sections


def parse_all(html_dir: Path = RAW_HTML_DIR) -> list[DocSection]:
    """Parse every HTML file in html_dir."""
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    all_sections: list[DocSection] = []

    html_files = list(html_dir.glob("*.html"))
    print(f"📄 Parsing {len(html_files)} HTML files...\n")

    for path in html_files:
        sections = parse_html_file(path)
        print(f"  {path.name:45s} → {len(sections):3d} sections")
        all_sections.extend(sections)

    # Save as JSONL
    out_path = PARSED_DIR / "sections.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for sec in all_sections:
            f.write(json.dumps(asdict(sec), ensure_ascii=False) + "\n")

    print(f"\n✅ Total sections extracted: {len(all_sections)}")
    print(f"💾 Saved to: {out_path}")
    return all_sections


if __name__ == "__main__":
    sections = parse_all()

    # 🔍 Show a sample so you can see what was extracted
    print("\n── Sample Section ──────────────────────────────────────")
    if sections:
        s = sections[2]
        print(f"Module      : {s.module_name}")
        print(f"Section ID  : {s.section_id}")
        print(f"Title       : {s.section_title[:80]}")
        print(f"URL         : {s.url}")
        print(f"Text preview: {s.text[:300]}...")
        print("────────────────────────────────────────────────────────")
