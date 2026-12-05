"""
PDF parser (CLAUDE.md §5), using PyMuPDF (`import pymupdf`).

Steps:

1. Read every text line with its page, position, font size and boldness.
2. Remove repeated page headers/footers: a line in the top or bottom margin
   whose text (digits replaced by '#') appears on at least 3 pages. This
   catches "Page 4 of 34", the eviCore address line, the UHC chapter header.
   A removed header that names a chapter ("Chapter 10: Our claims process")
   is kept as the page's top-level heading (see `remove_page_furniture`).
3. Drop table-of-contents lines (dot leaders, "Definitions......... 3").
4. Detect headings from font size and boldness (rules in `_is_heading_style`).
   A heading's level comes from its font size: the largest heading size in
   the document is level 1, the next level 2, and so on.
5. Everything else is body text. Lines of the same PyMuPDF block are joined
   into one paragraph (a block is roughly a paragraph or a table cell).

PDF bookmarks were considered and not used: they are good in some files
(eviCore) but useless in others (CMS chapter 1 has 5 bookmarks for 325
pages; chapter 29's are full of letter-template sentences).

If a file yields no headings at all, the chunker still works: every chunk
then carries just its page number, and citations use the page.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf

from app.core.enums import Payer
from app.retrieval.documents import PAYER_DISPLAY, DocMeta, ParsedDocument, doc_meta
from app.retrieval.sections import SectionBuilder, fold_small_sections

MARGIN = 0.08               # top/bottom 8% of the page height counts as header/footer zone
MIN_REPEAT_PAGES = 3        # a margin line on this many pages is page furniture
MAX_HEADING_WORDS = 15
RARE_SHARE = 0.15           # a font size used for < 15% of the characters can be a heading size
MIN_SECTION_WORDS = 30      # a "heading" introducing fewer words is an inline label (fold_small_sections)
DOT_LEADER = re.compile(r"(\.\s?){4,}\s*\d*\s*$")
RUNNING_TITLE = re.compile(r"^(Chapter\s+\d+\s*[:\-–]\s*\S.*|.*\bsupplement)$", re.IGNORECASE)


@dataclass
class Line:
    page: int               # 1-based
    block: int
    y0: float
    y1: float
    text: str
    size: float             # largest span size on the line
    bold: bool              # every non-blank span is bold


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()


def read_lines(doc: pymupdf.Document) -> List[Line]:
    out: List[Line] = []
    for pno, page in enumerate(doc, start=1):
        for bno, block in enumerate(page.get_text("dict")["blocks"]):
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                if abs(line["dir"][1]) > 0.01:
                    continue        # rotated text: eviCore prints the guideline name sideways on every page
                text = " ".join("".join(s["text"] for s in line["spans"]).split())
                out.append(Line(pno, bno, line["bbox"][1], line["bbox"][3], text,
                                max(round(s["size"], 1) for s in spans), all(_is_bold(s) for s in spans)))
    return out


def _norm(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())


def remove_page_furniture(lines: List[Line], page_heights: Dict[int, float]
                          ) -> Tuple[List[Line], int, Dict[int, str]]:
    """
    Drop repeated header/footer lines.

    Returns (kept lines, number removed, running titles by page). A running
    title is a removed header that names a chapter or supplement, e.g. the
    UHC guide's "Chapter 10: Our claims process". In that guide the chapter
    title appears in the body only in the table of contents; on the
    chapter's own pages it exists only as this header. So it is kept as the
    page's top-level heading instead of being thrown away.
    """
    def in_margin(l: Line) -> bool:
        h = page_heights[l.page]
        return l.y0 < MARGIN * h or l.y1 > (1 - MARGIN) * h

    pages_with: Dict[str, set] = defaultdict(set)
    for l in lines:
        if in_margin(l):
            pages_with[_norm(l.text)].add(l.page)
    furniture = {t for t, pages in pages_with.items() if len(pages) >= MIN_REPEAT_PAGES}
    kept, titles = [], {}
    for l in lines:
        if in_margin(l) and _norm(l.text) in furniture:
            if l.y0 < MARGIN * page_heights[l.page] and RUNNING_TITLE.match(l.text):
                titles.setdefault(l.page, l.text)
        else:
            kept.append(l)
    return kept, len(lines) - len(kept), titles


@dataclass(frozen=True)
class FontProfile:
    body: float                       # size carrying the most non-bold characters = ordinary text
    large_heading_sizes: frozenset    # sizes >= body + 2pt that are rare in the document


def font_profile(lines: List[Line]) -> FontProfile:
    """
    Why "rare": headings are a small share of any document. In the eviCore
    PDFs the most common non-bold size is 9pt (the reference lists), so the
    real 12pt body text is "larger than body"; it is not rare (about 30% of
    the characters), which is what keeps it from being read as headings.
    """
    nonbold, every = Counter(), Counter()
    for l in lines:
        every[l.size] += len(l.text)
        if not l.bold:
            nonbold[l.size] += len(l.text)
    body = nonbold.most_common(1)[0][0] if nonbold else 10.0
    total = sum(every.values()) or 1
    large = frozenset(s for s, n in every.items() if s >= body + 2 and n / total < RARE_SHARE)
    return FontProfile(body, large)


def _is_heading_style(l: Line, fonts: FontProfile, shares_row: bool) -> bool:
    """
    A heading is a short line that is not one cell of a table row (another
    line at the same height) and is either
      - in one of the rare large sizes, or
      - bold, at body size or larger.
    """
    words = l.text.split()
    if not (1 <= len(words) <= MAX_HEADING_WORDS) or sum(c.isalpha() for c in l.text) < 3:
        return False
    if shares_row or DOT_LEADER.search(l.text) or l.text.endswith((",", ";")):
        return False
    if l.text.startswith("(Rev."):
        return False        # CMS revision stamps under each section number are bold but not headings
    return l.size in fonts.large_heading_sizes or (l.bold and l.size >= fonts.body - 0.1)


def _title(meta: DocMeta, doc: pymupdf.Document) -> str:
    title = (doc.metadata or {}).get("title") or meta.source_file
    title = " ".join(title.split())
    if meta.payer == Payer.MEDICARE:
        m = re.search(r"Chapter\s+\d+\s*[-–]\s*[^\n]+", doc[0].get_text())
        if m:
            title = f"{title}, {' '.join(m.group(0).split())}"
    name = PAYER_DISPLAY[meta.payer].split(" (")[0]
    return title if name.lower() in title.lower() else f"{name}: {title}"


def parse_pdf(path: Path | str, meta: Optional[DocMeta] = None) -> ParsedDocument:
    path = Path(path)
    meta = meta or doc_meta(path)
    doc = pymupdf.open(path)
    title = _title(meta, doc)
    heights = {pno: page.rect.height for pno, page in enumerate(doc, start=1)}

    lines, removed, running = remove_page_furniture(read_lines(doc), heights)
    lines = [l for l in lines if not DOT_LEADER.search(l.text)]          # table-of-contents entries
    fonts = font_profile(lines)

    # Lines that share a row with another line on the same page are table cells / side labels.
    rows: Dict[Tuple[int, int], int] = Counter((l.page, round(l.y0)) for l in lines)
    is_heading = [_is_heading_style(l, fonts, rows[(l.page, round(l.y0))] > 1) for l in lines]

    # Heading levels: rank the distinct heading sizes, largest first.
    sizes = sorted({l.size for l, h in zip(lines, is_heading) if h}, reverse=True)
    level_of = {s: i + 1 for i, s in enumerate(sizes)}

    builder = SectionBuilder()
    para: List[str] = []
    para_page: Optional[int] = None
    para_key: Optional[Tuple[int, int]] = None

    def flush() -> None:
        nonlocal para, para_page
        if para:
            builder.text(_join(para), para_page)
        para, para_page = [], None

    i = 0
    chapter: Optional[str] = None
    while i < len(lines):
        l = lines[i]
        # A new running chapter/supplement title (from the page header) opens a level-0 section,
        # which closes every heading still open from earlier pages.
        page_title = running.get(l.page)
        if page_title and page_title != chapter:
            flush()
            chapter = page_title
            builder.heading(0, page_title)
            para_key = None
        if is_heading[i]:
            flush()
            # Merge a heading that wraps onto the next line(s): same page and style, and the
            # next line starts right below (gap under ~half a line). PyMuPDF sometimes puts
            # the wrapped half in its own block, so the block number is not required to match.
            text, j = l.text, i + 1
            while (j < len(lines) and is_heading[j] and lines[j].page == l.page
                   and lines[j].size == l.size and lines[j].bold == l.bold
                   and -0.5 * l.size <= lines[j].y0 - lines[j - 1].y1 < 0.6 * l.size):
                text += " " + lines[j].text
                j += 1
            builder.heading(level_of[l.size], text)
            i = j
            para_key = None
            continue
        key = (l.page, l.block)
        if key != para_key:
            flush()
            para_key, para_page = key, l.page
        para.append(l.text)
        i += 1
    flush()

    sections, folded = fold_small_sections(builder.finish(), MIN_SECTION_WORDS)
    return ParsedDocument(meta=meta, title=title, sections=sections,
                          headings_detected=builder.headings - folded, dropped_sections=builder.dropped,
                          furniture_lines_removed=removed, labels_folded=folded)


def _join(lines: List[str]) -> str:
    """Join wrapped lines; re-attach words hyphenated across a line break ("authori-" + "zation")."""
    out = ""
    for t in lines:
        if out.endswith("-") and t[:1].islower():
            out = out[:-1] + t
        else:
            out = f"{out} {t}" if out else t
    return out
