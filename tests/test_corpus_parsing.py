"""
Parsing and chunking checks on the REAL corpus (offline: no models, ~15 s).

These back the stage-3 acceptance points that do not need embeddings:
no chunk carries another payer's metadata, and the Aetna Background and
References sections never reach the index.
"""

from __future__ import annotations

import re

import pytest

from app.core.config import get_settings
from app.retrieval import chunker
from app.retrieval.documents import doc_meta
from app.retrieval.index import corpus_files, flatten, parse_corpus


@pytest.fixture(scope="module")
def real():
    return parse_corpus(get_settings().corpus_dir)


def test_every_corpus_file_is_parsed(real):
    names = {doc.meta.source_file for doc, _, _ in real}
    assert names == {p.name for p in corpus_files(get_settings().corpus_dir)}
    assert len(names) == 15
    for doc, chunks, _ in real:
        assert chunks, doc.meta.source_file


def test_chunk_payer_always_matches_its_file(real):
    for c in flatten(real):
        m = doc_meta(c.metadata["source_file"])
        assert (c.metadata["payer"], c.metadata["doc_type"], c.metadata["procedure"]) == \
               (m.payer.value, m.doc_type.value, m.procedure)


def test_aetna_background_and_references_are_not_indexed(real):
    for doc, chunks, _ in real:
        if not doc.meta.source_file.startswith("aetna__coverage"):
            continue
        assert "Background" in doc.dropped_sections and "References" in doc.dropped_sections
        for c in chunks:
            top = c.metadata["section"].split(" > ")[0]
            assert top in ("Policy", "Appendix") or "Codes" in top, (c.chunk_id, top)


def test_known_background_text_absent():
    # A Background sub-heading of CPB 0660, and a phrase from its literature review headings.
    real_chunks = flatten(parse_corpus(get_settings().corpus_dir))
    aetna_knee = " ".join(c.text for c in real_chunks if c.metadata["source_file"] == "aetna__coverage__knee.html")
    assert "Robotic-Assisted Versus Conventional Total Knee Arthroplasty" not in aetna_knee
    assert "at least 12 weeks of non-surgical treatment" in aetna_knee          # the Policy is there


def test_no_reference_sections_anywhere(real):
    pattern = re.compile(r"(^| > )(references?|bibliography)\b", re.IGNORECASE)
    for c in flatten(real):
        assert not pattern.search(c.metadata["section"]), c.chunk_id


def test_chunk_sizes_within_limits(real):
    for c in flatten(real):
        # A small last piece may be folded into the chunk before it, so new text can pass the
        # 400-word target, but never so far that body + overlap passes the 500-word maximum.
        assert chunker.MIN_CHUNK_WORDS <= c.body_words <= chunker.MAX_WORDS - chunker.OVERLAP_WORDS, c.chunk_id
        body = c.text.split("\n\n", 1)[1]
        assert len(body.split()) <= chunker.MAX_WORDS, c.chunk_id


def test_uhc_guide_sections_carry_their_real_chapter(real):
    """The UHC chapter titles exist only as running page headers; sections must use them."""
    uhc = [c for c in flatten(real) if c.metadata["source_file"] == "uhc__manual.pdf"]
    corrected = [c for c in uhc if "Corrected (replacement) claim submissions" in c.metadata["section"]
                 and c.metadata.get("page") in (143, 160)]
    assert corrected
    assert all(c.metadata["section"].startswith("Chapter 10: Our claims process") for c in corrected)


def test_key_rules_survive_parsing(real):
    """The facts CLAUDE.md §5 says the corpus states must be in some chunk of the right file."""
    text = {}
    for c in flatten(real):
        text.setdefault(c.metadata["source_file"], []).append(c.text)
    joined = {k: " ".join(v) for k, v in text.items()}
    assert "90 days after the date of service" in joined["cigna__manual__filing.html"]
    assert "12 months" in joined["cms__manual__ch01-billing.pdf"]
    assert "6 weeks" in joined["cigna__coverage__spine-mri.pdf"]
    assert "InterQual" in joined["uhc__coverage__knee.pdf"]
