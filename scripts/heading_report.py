"""
Heading-quality report for the parsed corpus (no embeddings, no index needed).

Written for the stage-3 heading-detection fix, to compare before and after:
  - words per chunk (min / median / max), for all files and for PDFs only
  - how many chunks have a section path containing a bullet or list-item
    line (a line that should never have been a heading)
  - the full section paths of the Medicare chunks that hold the claim filing
    limit (ch. 1 §70) and its exceptions (§70.7)

Run: python -m scripts.heading_report
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import Counter

from app.core.config import get_settings
from app.retrieval.index import parse_corpus

# A path component starting with one of these was a bullet/list line promoted to a heading.
# Kept separate from the parser's own rule on purpose, so the report checks the parser
# instead of repeating it.
BULLET_COMPONENT = re.compile(r"^(?:[•▪◦‣∙·●○■□➢➤✓*»]|[-–—o]\s|\d{1,2}[.)]\s)")

MEDICARE_TARGETS = ("70 - Time Limitations for Filing", "70.7 - Exceptions Allowing Extension")


def summary(values) -> str:
    return f"{min(values)} / {statistics.median(values):.0f} / {max(values)}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parsed = parse_corpus(get_settings().corpus_dir)
    chunks = [c for _, cs, _ in parsed for c in cs]
    pdf_chunks = [c for c in chunks if c.metadata["source_file"].endswith(".pdf")]

    print(f"Policy chunks: {len(chunks)} (PDF: {len(pdf_chunks)})")
    print(f"Words per chunk, all files  (min / median / max): {summary([c.body_words for c in chunks])}")
    print(f"Words per chunk, PDFs only  (min / median / max): {summary([c.body_words for c in pdf_chunks])}")
    print(f"Chunks under 30 words: {sum(c.body_words < 30 for c in chunks)}")

    print("\nHeadings per file (after folding inline labels):")
    for doc, cs, _ in parsed:
        print(f"  {doc.meta.source_file:34s} headings {doc.headings_detected:5d}  chunks {len(cs):5d}  "
              f"median words {statistics.median([c.body_words for c in cs]) if cs else 0:.0f}")

    def bullet_in_path(c) -> bool:
        return any(BULLET_COMPONENT.match(p) for p in str(c.metadata["section"]).split(" > "))

    bad = [c for c in chunks if bullet_in_path(c)]
    print(f"\nChunks whose section path contains a bullet/list-item line: {len(bad)}")
    for f, n in Counter(c.metadata["source_file"] for c in bad).most_common():
        print(f"  {f}: {n}")
    for c in bad[:10]:
        print(f"  e.g. {c.chunk_id}: {c.metadata['section'][:160]}")

    print("\nMedicare claim-filing chunks (ch. 1 §70 and §70.7):")
    for c in chunks:
        if c.metadata["source_file"] == "cms__manual__ch01-billing.pdf":
            last = str(c.metadata["section"]).split(" > ")[-1]
            if last.startswith(MEDICARE_TARGETS):
                print(f"  {c.chunk_id} p.{c.metadata.get('page')} ({c.body_words} words)")
                print(f"    section: {c.metadata['section']}")


if __name__ == "__main__":
    main()
