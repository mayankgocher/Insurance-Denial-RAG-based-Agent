"""
Checks that tie what the LLM says to the retrieved text (CLAUDE.md §10).

These are the main guard against invented values and invented citations:

- `quote_in_chunk`: an extracted value comes with a verbatim quote and a
  source id; the quote must really occur in that chunk. Comparison is after
  normalising whitespace, case, curly quotes and dashes (PDF text extraction
  and the model both vary those), nothing more: no fuzzy matching. A quote
  shortened with "..." is checked piece by piece (each piece verbatim, in
  order, at least MIN_QUOTE_WORDS words).
- `value_in_quote`: the quote must also contain the number it is supposed
  to support ("three (3) months" supports 3; "at least half" supports 0.5).
  A correct quote next to a different number is still rejected.
- `citations` / `strip_invalid_citations`: every [S#] in generated text must
  name a passage that was actually in the context; others are removed.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from app.retrieval.search import Candidate, RetrievalResult

MIN_QUOTE_WORDS = 3          # "12" or "weeks" alone would match almost anything

_TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                            "—": "-", "‑": "-", " ": " ", "­": ""})

NUMBER_WORDS: Dict[str, float] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "eighteen": 18, "twenty": 20, "thirty": 30,
    "sixty": 60, "ninety": 90, "half": 0.5, "one-half": 0.5, "quarter": 0.25, "one-quarter": 0.25,
    "a year": 1, "one year": 1,
}

# [S2], and the full-width 【S2】 some models write; valid ones are rewritten as [S2].
CITATION = re.compile(r"[\[【]\s*(S\d+|C\d+)\s*[\]】]")
# A passage id written without brackets ("see S2"): never meaningful to a reader.
BARE_SOURCE_ID = re.compile(r"\bS\d+\b")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    return " ".join(text.lower().split())


def quote_pieces(quote: str) -> List[str]:
    """
    The quote split at "..." (normalise() turns "…" into "..."), each piece
    trimmed of surrounding punctuation; empty pieces (a leading or trailing
    "...") dropped. A contiguous quote is one piece.
    """
    pieces = (piece.strip(" .,;:\"'") for piece in normalise(quote).split("..."))
    return [piece for piece in pieces if piece]


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    """
    Every piece of the quote occurs verbatim in the chunk, in order, and has
    at least MIN_QUOTE_WORDS words.

    Pieces (a quote shortened with "...") are accepted since stage 5: the
    model sometimes writes "must be filed ... no later than 12 months", and a
    correct value was rejected for it (logs/stage-5-eval.txt l.11-15, l.61-67).
    Each piece is still checked word for word, so only the omission is new.
    """
    pieces = quote_pieces(quote)
    if not pieces:
        return False
    text, start = normalise(chunk_text), 0
    for piece in pieces:
        if len(piece.split()) < MIN_QUOTE_WORDS:
            return False
        found = text.find(piece, start)
        if found < 0:
            return False
        start = found + len(piece)
    return True


def numbers_in(text: str) -> Set[float]:
    t = normalise(text)
    found = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", t)}
    found |= {float(p) / 100 for p in re.findall(r"(\d+(?:\.\d+)?)\s*%", t)}
    for word, value in NUMBER_WORDS.items():
        if re.search(r"\b" + re.escape(word) + r"\b", t):
            found.add(float(value))
    return found


def value_in_quote(value: float, quote: str) -> bool:
    """The number occurs inside one piece of the quote (not assembled across a "...")."""
    return any(abs(value - n) < 1e-9 for piece in quote_pieces(quote) for n in numbers_in(piece))


def chunk_index(retrieval: RetrievalResult) -> Dict[str, Candidate]:
    """S# -> the kept chunk, for every chunk handed to the LLM."""
    return {c.source_id: c for _, chunks in retrieval.sections() for c in chunks if c.source_id}


def citations(text: str) -> List[str]:
    return CITATION.findall(text)


def strip_invalid_citations(text: str, valid: Iterable[str]) -> Tuple[str, List[str]]:
    """Remove [X#] markers that do not name a passage in the context. Returns (text, removed ids)."""
    valid_set = set(valid)
    removed: List[str] = []

    def repl(m: re.Match) -> str:
        if m.group(1) in valid_set:
            return f"[{m.group(1)}]"
        removed.append(m.group(1))
        return ""

    cleaned = CITATION.sub(repl, text)
    cleaned = re.sub(r"[ \t]*\((?:see)?[ \t]*\)", "", cleaned)      # "(see [S9])" -> "(see )" -> ""
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)          # "text [S9]." -> "text ."-> "text."
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned, removed


def unsupported_numbers(text: str, sources: Sequence[str]) -> List[str]:
    """
    Numbers in generated text that appear nowhere in the input it was given.
    Citation ids ([S2]) are ignored. Used to flag, not to rewrite: the model
    may only restate numbers it was handed (CLAUDE.md §10.2).
    """
    allowed = set()
    for s in sources:
        allowed |= {m for m in re.findall(r"\d+(?:[.,]\d+)?", normalise(s))}
    body = CITATION.sub("", normalise(text))
    out = []
    for n in re.findall(r"\d+(?:[.,]\d+)?", body):
        if n not in allowed and n not in out:
            out.append(n)
    return out
