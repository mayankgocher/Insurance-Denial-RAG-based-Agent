"""
Chunking (CLAUDE.md §7, ingestion step 2).

Rules:
- Work inside one section at a time, so a chunk never spans two sections.
- Target 200-400 words, hard maximum ~500. A short section is one chunk.
- A long section is split on paragraph boundaries; a paragraph longer than
  the target is split on sentence boundaries (and, for a single enormous
  "sentence" such as a code list, on words).
- Consecutive chunks of the same section overlap by ~50 words, so a rule
  that straddles a split is still readable in at least one chunk.
- Every chunk's text starts with its breadcrumb, e.g.
  "Aetna CPB 0660: Knee Arthroplasty > Policy > Medical Necessity",
  because the reranker and the LLM see only the chunk, not the document.

Word counts are of the body (without breadcrumb and overlap) unless noted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.core.carc import carc_table
from app.core.enums import DocType, Payer
from app.retrieval.documents import NO_PROCEDURE, ParsedDocument, Section

TARGET_WORDS = 400          # start a new chunk before going over this
MAX_WORDS = 500             # nothing (body + overlap) goes over this
OVERLAP_WORDS = 50
MIN_TAIL_WORDS = 60         # a last piece smaller than this is folded into the chunk before it
MIN_CHUNK_WORDS = 5         # smaller chunks are noise ("Guideline Page", "Code")
BREADCRUMB_DEPTH = 3        # how many trailing headings to show in the breadcrumb

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


@dataclass
class Chunk:
    chunk_id: str
    text: str                       # breadcrumb + body, what gets embedded and shown
    body_words: int                 # words of new content (excluding breadcrumb and overlap)
    metadata: Dict[str, object] = field(default_factory=dict)


def _words(text: str) -> int:
    return len(text.split())


def _split_long(paragraph: str, limit: int) -> List[str]:
    """Split a paragraph over `limit` words into pieces of at most `limit` words."""
    if _words(paragraph) <= limit:
        return [paragraph]
    pieces: List[str] = []
    current: List[str] = []
    for sentence in _SENTENCE_END.split(paragraph):
        if _words(sentence) > limit:                       # a code list or table with no full stops
            words = sentence.split()
            sentence_parts = [" ".join(words[i:i + limit]) for i in range(0, len(words), limit)]
        else:
            sentence_parts = [sentence]
        for part in sentence_parts:
            if current and _words(" ".join(current)) + _words(part) > limit:
                pieces.append(" ".join(current))
                current = []
            current.append(part)
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_section(section: Section) -> List[Tuple[str, int, Optional[int]]]:
    """
    Split one section's paragraphs into chunk bodies.

    Returns [(body, new_words, page)]: `body` includes the overlap from the
    previous chunk; `new_words` does not; `page` is where the new text starts.
    """
    pieces: List[Tuple[str, Optional[int]]] = []
    for text, page in zip(section.paragraphs, section.paragraph_pages):
        pieces.extend((p, page) for p in _split_long(text, TARGET_WORDS))

    groups: List[List[Tuple[str, Optional[int]]]] = []
    current: List[Tuple[str, Optional[int]]] = []
    for piece in pieces:
        if current and sum(_words(t) for t, _ in current) + _words(piece[0]) > TARGET_WORDS:
            groups.append(current)
            current = []
        current.append(piece)
    if current:
        groups.append(current)

    # A small last group is folded into the one before it, if the result stays under the maximum.
    if len(groups) > 1:
        last_words = sum(_words(t) for t, _ in groups[-1])
        prev_words = sum(_words(t) for t, _ in groups[-2])
        if last_words < MIN_TAIL_WORDS and prev_words + last_words + OVERLAP_WORDS <= MAX_WORDS:
            groups[-2].extend(groups.pop())

    out: List[Tuple[str, int, Optional[int]]] = []
    previous_body = ""
    for group in groups:
        new_text = "\n".join(t for t, _ in group)
        overlap = " ".join(previous_body.split()[-OVERLAP_WORDS:]) if previous_body else ""
        body = f"... {overlap}\n{new_text}" if overlap else new_text
        out.append((body, _words(new_text), group[0][1]))
        previous_body = new_text
    return out


def breadcrumb(title: str, path: Tuple[str, ...]) -> str:
    return " > ".join((title,) + tuple(path[-BREADCRUMB_DEPTH:]))


def section_label(section: Section) -> str:
    """The `section` metadata: the full heading path; the page if there is no heading (PDF)."""
    if section.path:
        return " > ".join(section.path)
    return f"page {section.page}" if section.page else "(introduction)"


def chunk_document(doc: ParsedDocument) -> Tuple[List[Chunk], int]:
    """All chunks of one parsed document. Returns (chunks, number of tiny chunks dropped)."""
    stem = doc.meta.source_file.rsplit(".", 1)[0]
    chunks: List[Chunk] = []
    dropped = 0
    for section in doc.sections:
        label = section_label(section)
        for body, new_words, page in split_section(section):
            if new_words < MIN_CHUNK_WORDS:
                dropped += 1
                continue
            chunk_id = f"{stem}#{len(chunks):04d}"
            meta: Dict[str, object] = {
                "payer": doc.meta.payer.value,
                "doc_type": doc.meta.doc_type.value,
                "procedure": doc.meta.procedure,
                "source_file": doc.meta.source_file,
                "title": doc.title,
                "section": label,
                "chunk_id": chunk_id,
            }
            if page is not None:
                meta["page"] = page                     # PDFs only; Chroma metadata cannot be None
            text = f"{breadcrumb(doc.title, section.path)}\n\n{body}"
            chunks.append(Chunk(chunk_id, text, new_words, meta))
    return chunks, dropped


def code_chunks() -> List[Chunk]:
    """
    One chunk per CARC code for the `codes` collection (ingestion step 4).

    Only the official X12 description is used. The AI-written `note` field
    is never indexed, so it can never be retrieved or cited (CLAUDE.md §6.2).
    """
    out: List[Chunk] = []
    for code, entry in sorted(carc_table().items()):
        text = entry.citable_text()
        out.append(Chunk(
            chunk_id=f"carc-{code}", text=text, body_words=_words(text),
            metadata={"payer": Payer.ALL.value, "doc_type": DocType.CODE_REFERENCE.value,
                      "procedure": NO_PROCEDURE, "source_file": "carc_denial_categories.json",
                      "title": "CARC code list", "section": f"CARC {code}", "chunk_id": f"carc-{code}",
                      "carc_code": code}))
    return out
