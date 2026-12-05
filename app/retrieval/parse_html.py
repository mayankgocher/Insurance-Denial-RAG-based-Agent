"""
HTML parser for the Aetna bulletins and the Cigna web pages (CLAUDE.md §5).

How it works, in reading order:

1. Remove page furniture: script, style, nav, header, footer (+ a few
   similar tags). If the page has a <main> element, only that is read.
2. Replace every heading (h2-h4) with a marker line, and put line breaks
   around block elements (p, li, div, tr, ...). Table cells are joined with
   " | " so a row stays one readable line.
3. Take the text and split it into lines: a marker line is a heading, every
   other non-empty line is a paragraph.

Why markers instead of walking the DOM: the Aetna headings sit inside
nested list items, so "the text after this heading" is awkward to get from
the tree, but trivial from the flattened text.

The <h1> is the page title, so it is used for the document title and not as
a section.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup, NavigableString

from app.core.enums import Payer
from app.retrieval.documents import PAYER_DISPLAY, DocMeta, ParsedDocument, doc_meta
from app.retrieval.sections import SectionBuilder

REMOVE_TAGS = ["script", "style", "nav", "header", "footer", "noscript", "form", "button", "svg", "iframe"]
BLOCK_TAGS = ["p", "li", "div", "tr", "table", "ul", "ol", "section", "article", "dd", "dt",
              "blockquote", "br", "aside", "figure", "figcaption", "caption"]
HEADING_LEVELS = {"h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
MARK = "\u0001"      # a control character that never appears in the pages

# Aetna Clinical Policy Bulletins: keep the Policy and the code lists, drop the
# literature review ("Background"), References, Policy History, etc.
# "Appendix" is kept: it holds the Kellgren-Lawrence grading table that the
# Policy criteria point to ("see Appendix").
# The code-list heading differs between bulletins ("Applicable CPT / HCPCS /
# ICD-10 Codes" vs "CPT Codes / HCPCS Codes / ICD-10 Codes"), hence "codes" in it.
def aetna_keeps(h2_title: str) -> bool:
    t = h2_title.lower()
    return t in ("policy", "appendix") or "codes" in t

# Cigna web pages: site navigation and promotional blocks that sit inside <main>.
CIGNA_BOILERPLATE = (
    "Interested in getting credentialed",
    "Find in-network providers",
    "View drug formularies",
    "Cigna for Health Care Professionals Online Portal",
    "More Coverage and Claims",
    "You May Also Be Interested In",
    "Related Resources",
    "Cookies",
)


def _clean(text: str) -> str:
    return " ".join(text.replace("\xa0", " ").split())


def _title(meta: DocMeta, soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    name = _clean(h1.get_text(" ")) if h1 else (soup.title.string if soup.title else meta.source_file)
    if meta.payer == Payer.AETNA:
        m = re.search(r"Number:\s*(\d{4})", soup.get_text(" ").replace("\xa0", " "))
        return f"Aetna CPB {m.group(1)}: {name}" if m else f"Aetna: {name}"
    return f"{PAYER_DISPLAY[meta.payer]}: {name}"


def parse_html(path: Path | str, meta: Optional[DocMeta] = None) -> ParsedDocument:
    path = Path(path)
    meta = meta or doc_meta(path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")
    title = _title(meta, soup)

    for tag in soup(REMOVE_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.body or soup

    for h1 in root.find_all("h1"):
        h1.decompose()                      # it is the document title, already captured
    for h in root.find_all(list(HEADING_LEVELS)):
        h.replace_with(NavigableString(f"\n{MARK}{HEADING_LEVELS[h.name]}{MARK}{_clean(h.get_text(' '))}\n"))
    for cell in root.find_all(["td", "th"]):
        cell.append(" | ")
    for el in root.find_all(BLOCK_TAGS):
        el.insert_before("\n")
        el.insert_after("\n")

    if meta.payer == Payer.AETNA:
        builder = SectionBuilder(keep_only=(2, aetna_keeps))
    else:
        builder = SectionBuilder(extra_drop=CIGNA_BOILERPLATE)

    for raw in root.get_text("").split("\n"):
        if raw.startswith(MARK):
            _, level, text = raw.split(MARK, 2)
            builder.heading(int(level), _clean(text))
        else:
            line = _clean(raw).strip(" |")
            if line:
                builder.text(line)

    return ParsedDocument(meta=meta, title=title, sections=builder.finish(),
                          headings_detected=builder.headings, dropped_sections=builder.dropped)
