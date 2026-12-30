"""
===============================================================================
MULTI-FORMAT DOCUMENT PARSERS & TEXT NORMALIZATION
===============================================================================
RAG Learning Note:
"Garbage In, Garbage Out" applies doubly to RAG. If PDF extraction jams column
headers into sentences or strips page numbers, citations become useless!

Each parser here returns `list[ParsedPage]`, preserving:
1. `page_number`   : Physical page (for PDFs) or logical page/section number
                     (for DOCX / Markdown / HTML / TXT) so every citation points
                     straight to where a fact originated.
2. `section_title` : Nearest heading above the text (used for Contextual
                     Retrieval enrichment AND section-aware summarization!).
3. Clean text      : Repairs PDF soft-hyphen line breaks, normalizes unicode
                     spaces, and collapses excessive blank lines without destroying
                     paragraph boundaries (`\n\n`) that Recursive Chunking needs.
===============================================================================
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from app.models.schemas import ParsedPage

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+){0,3}\.?\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9\s\-:]{4,60})$"
)


def compute_content_hash(content: bytes) -> str:
    """Compute SHA-256 hash of raw file bytes for idempotent deduplication."""
    return hashlib.sha256(content).hexdigest()


def clean_extracted_text(text: str) -> str:
    """
    Normalize raw extracted text while preserving paragraph & heading breaks.
    - Removes NUL bytes and weird PDF control characters
    - Repairs hyphenated line wraps (`optimiza-\ntion` -> `optimization`)
    - Collapses 3+ consecutive newlines into double-newline paragraph breaks
    """
    if not text:
        return ""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words broken across PDF lines by a trailing hyphen
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse horizontal runs of spaces/tabs on each line
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    normalized = "\n".join(lines)
    # Preserve blank-line paragraph separators (`\n\n`) while trimming bloat
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _infer_heading(text: str, fallback: str) -> str:
    """Best-effort heading detector for plain PDF/TXT pages."""
    for line in text.splitlines()[:8]:
        stripped = line.strip()
        if not stripped:
            continue
        md = _MD_HEADING_RE.match(stripped)
        if md:
            return md.group(2).strip()[:100]
        if len(stripped) <= 90 and _NUMBERED_HEADING_RE.match(stripped):
            return stripped[:100]
    return fallback


def parse_pdf(file_bytes: bytes) -> list[ParsedPage]:
    """Parse a PDF page-by-page using `pypdf`, tracking physical page numbers."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[ParsedPage] = []
    current_section = "Introduction"

    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = clean_extracted_text(raw)
        if not cleaned:
            continue
        current_section = _infer_heading(cleaned, current_section)
        pages.append(
            ParsedPage(
                page_number=idx,
                text=cleaned,
                section_title=current_section,
            )
        )
    return pages


def parse_docx(file_bytes: bytes) -> list[ParsedPage]:
    """
    Parse a Word `.docx` document, grouping content by Heading styles so every
    logical section has an accurate `section_title` (and includes table text).
    """
    doc = DocxDocument(io.BytesIO(file_bytes))
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name or style_name == "title":
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            current_heading = text[:100]
            current_lines.append(f"## {text}")
        else:
            current_lines.append(text)

    # Extract tables cleanly as pipe-delimited markdown rows
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            current_lines.append("\n".join(rows))

    if current_lines:
        sections.append((current_heading, current_lines))

    pages: list[ParsedPage] = []
    for idx, (heading, lines) in enumerate(sections, start=1):
        cleaned = clean_extracted_text("\n\n".join(lines))
        if cleaned:
            pages.append(
                ParsedPage(page_number=idx, text=cleaned, section_title=heading)
            )
    return pages


def parse_markdown(file_bytes: bytes) -> list[ParsedPage]:
    """
    Parse Markdown by splitting on `#`, `##`, and `###` headings.
    Each section becomes a logical page with exact `section_title` preserved!
    """
    raw = file_bytes.decode("utf-8", errors="replace")
    cleaned = clean_extracted_text(raw)
    if not cleaned:
        return []

    matches = list(_MD_HEADING_RE.finditer(cleaned))
    if not matches:
        return [ParsedPage(page_number=1, text=cleaned, section_title="Document")]

    pages: list[ParsedPage] = []
    # Preamble text before first heading (if any)
    preamble = cleaned[: matches[0].start()].strip()
    if preamble:
        pages.append(
            ParsedPage(page_number=1, text=preamble, section_title="Overview")
        )

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        section_text = cleaned[start:end].strip()
        heading_title = match.group(2).strip()[:100]
        if section_text:
            pages.append(
                ParsedPage(
                    page_number=len(pages) + 1,
                    text=section_text,
                    section_title=heading_title,
                )
            )
    return pages


def parse_html(file_bytes: bytes) -> list[ParsedPage]:
    """Parse HTML by stripping scripts/styles/nav and extracting structured text."""
    raw = file_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else "Web Document"
    sections: list[tuple[str, list[str]]] = []
    current_heading = title[:100]
    current_lines: list[str] = []

    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre"]):
        txt = elem.get_text(" ", strip=True)
        if not txt:
            continue
        if elem.name in ("h1", "h2", "h3", "h4"):
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            current_heading = txt[:100]
            current_lines.append(f"## {txt}")
        else:
            current_lines.append(txt)

    if current_lines:
        sections.append((current_heading, current_lines))

    if not sections:
        fallback_text = clean_extracted_text(soup.get_text("\n"))
        return (
            [ParsedPage(page_number=1, text=fallback_text, section_title=title[:100])]
            if fallback_text
            else []
        )

    pages: list[ParsedPage] = []
    for idx, (heading, lines) in enumerate(sections, start=1):
        cleaned = clean_extracted_text("\n\n".join(lines))
        if cleaned:
            pages.append(
                ParsedPage(page_number=idx, text=cleaned, section_title=heading)
            )
    return pages


def parse_txt(file_bytes: bytes, chars_per_page: int = 3500) -> list[ParsedPage]:
    """Parse plain `.txt` files into logical paragraph-aligned pages."""
    raw = file_bytes.decode("utf-8", errors="replace")
    cleaned = clean_extracted_text(raw)
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    pages: list[ParsedPage] = []
    buffer: list[str] = []
    buf_len = 0
    current_section = "General"

    for para in paragraphs:
        if buf_len + len(para) > chars_per_page and buffer:
            page_text = "\n\n".join(buffer)
            current_section = _infer_heading(page_text, current_section)
            pages.append(
                ParsedPage(
                    page_number=len(pages) + 1,
                    text=page_text,
                    section_title=current_section,
                )
            )
            buffer = []
            buf_len = 0
        buffer.append(para)
        buf_len += len(para)

    if buffer:
        page_text = "\n\n".join(buffer)
        current_section = _infer_heading(page_text, current_section)
        pages.append(
            ParsedPage(
                page_number=len(pages) + 1,
                text=page_text,
                section_title=current_section,
            )
        )
    return pages


def parse_document(filename: str, file_bytes: bytes) -> list[ParsedPage]:
    """Dispatch document bytes to the appropriate format parser."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        pages = parse_pdf(file_bytes)
    elif ext == ".docx":
        pages = parse_docx(file_bytes)
    elif ext in (".md", ".markdown"):
        pages = parse_markdown(file_bytes)
    elif ext in (".html", ".htm"):
        pages = parse_html(file_bytes)
    elif ext == ".txt":
        pages = parse_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    if not pages:
        raise ValueError(
            f"Could not extract any readable text from '{filename}'. "
            "If this is a scanned PDF, OCR preprocessing is required."
        )
    return pages
