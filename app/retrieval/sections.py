"""
Turning a stream of (heading | paragraph) events into `Section`s, and the
rules for which sections are dropped (CLAUDE.md §5 "Parsing rules").

Both parsers (HTML and PDF) walk their document in reading order and call
`heading(level, text)` / `text(paragraph)`. Keeping that logic here means the
drop rules are written once and tested once.

Dropping a heading drops everything under it until a heading of the same or
a higher level appears, so e.g. all of Aetna's "Background" sub-sections go
with it.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from app.retrieval.documents import Section

# Sections that are never useful as policy evidence, in any document.
#  - references / bibliographies: CLAUDE.md §5 says strip them
#  - tables of contents: lists of headings with page numbers; they match every query weakly
#  - revision / transmittal history: lists of change dates, not rules
DROP_HEADING_PATTERNS: Tuple[re.Pattern, ...] = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"^references?\b",
    r"^bibliography\b",
    r"^works cited\b",
    r"^(table of )?contents$",
    r"^policy history\b",
    r"^transmittals?\b",
))


def is_dropped_heading(text: str, extra: Iterable[str] = ()) -> bool:
    """True for headings whose whole section is removed. `extra` = per-file boilerplate (prefix match)."""
    t = " ".join(text.split()).strip(" :")
    if any(p.search(t) for p in DROP_HEADING_PATTERNS):
        return True
    low = t.lower()
    return any(low.startswith(e.lower()) for e in extra)


def fold_small_sections(sections: List[Section], min_words: int,
                        keep: Callable[[str], bool] = lambda heading: False) -> Tuple[List[Section], int]:
    """
    Treat a "heading" that introduces fewer than `min_words` words as an
    inline label of the section before it, not as a section of its own.

    Why: PDF headings are guessed from bold/size. In table-heavy PDFs (the
    UHC guide) every bold table label looks like a heading, which would cut
    the text into hundreds of 5-word "sections". A label is folded only into
    the section that encloses it (the previous section's path is a prefix
    of the label's parent path), so text never moves between real sections.
    The label text is kept as a paragraph, so nothing is lost.

    `keep(heading)` marks headings that are certainly real (numbered manual
    sections such as "70.2 - Definition of a Claim"): those are never folded,
    however short, so a citation never names the parent for a sub-section's text.

    Returns (sections, number folded). Used for PDFs only: HTML headings are
    real <h2>-<h4> tags.
    """
    out: List[Section] = []
    folded = 0
    for s in sections:
        prev = out[-1] if out else None
        if (prev is not None and s.path and s.words < min_words and not keep(s.path[-1])
                and s.path[:len(prev.path)] == prev.path and len(s.path) > len(prev.path)):
            prev.add(" > ".join(s.path[len(prev.path):]), s.page)
            for text, page in zip(s.paragraphs, s.paragraph_pages):
                prev.add(text, page)
            folded += 1
        else:
            out.append(s)
    return out, folded


class SectionBuilder:
    """
    Collects sections from heading/text events.

    keep_only: if given, `(level, is_allowed)`: text is kept only when the
    open heading at that level passes `is_allowed(title)` (used for the
    Aetna bulletins: keep "Policy" and the code lists, drop "Background").
    Text before the first heading at that level is then dropped too.
    """

    def __init__(self, extra_drop: Sequence[str] = (),
                 keep_only: Optional[Tuple[int, Callable[[str], bool]]] = None) -> None:
        self.extra_drop = tuple(extra_drop)
        self.keep_only = keep_only
        self.stack: List[Tuple[int, str, bool]] = []      # (level, title, dropped)
        self.sections: List[Section] = []
        self.dropped: List[str] = []                       # titles of dropped top headings, for the log
        self.headings = 0
        self._current = Section(path=())

    # ── events ──────────────────────────────────────────────────────────
    def heading(self, level: int, text: str) -> None:
        text = " ".join(text.split())
        if not text:
            return
        self.headings += 1
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        parent_dropped = bool(self.stack) and self.stack[-1][2]
        dropped = parent_dropped or is_dropped_heading(text, self.extra_drop)
        if self.keep_only and level == self.keep_only[0]:
            dropped = dropped or not self.keep_only[1](text.strip(" :"))
        if dropped and not parent_dropped:
            self.dropped.append(text)
        self.stack.append((level, text, dropped))
        self._start_section()

    def text(self, paragraph: str, page: Optional[int] = None) -> None:
        if self._is_dropped():
            return
        self._current.add(paragraph, page)

    def finish(self) -> List[Section]:
        self._flush()
        return self.sections

    # ── internals ───────────────────────────────────────────────────────
    def _is_dropped(self) -> bool:
        if self.stack and self.stack[-1][2]:
            return True
        if self.keep_only:
            # Text must sit under an allowed heading at the keep level.
            return not any(level == self.keep_only[0] for level, _, _ in self.stack)
        return False

    def _start_section(self) -> None:
        self._flush()
        self._current = Section(path=tuple(title for _, title, _ in self.stack))

    def _flush(self) -> None:
        if self._current.paragraphs:
            self.sections.append(self._current)
