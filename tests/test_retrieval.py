"""
Offline tests for ingestion and retrieval (CLAUDE.md §14 stage 3).

They run on the tiny generated corpus in tests/retrieval_fixtures.py with
fake models, so they need no network and no model download.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.enums import DenialCategory, DocType, Payer
from app.core.routing import QueryTemplate, RetrievalTask
from app.retrieval import chunker
from app.retrieval.chunker import Chunk, chunk_document, code_chunks, split_section
from app.retrieval.documents import Section, doc_meta
from app.retrieval.index import build_index, flatten, open_client, parse_corpus
from app.retrieval.parse_html import parse_html
from app.retrieval.parse_pdf import parse_pdf
from app.retrieval.search import RetrievalRequest, Retriever, build_where, keyword_query, rrf, tokenize
from app.retrieval.sections import SectionBuilder, fold_small_sections, is_dropped_heading
from tests.retrieval_fixtures import FakeEmbedder, FakeReranker, write_tiny_corpus


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    return write_tiny_corpus(tmp_path_factory.mktemp("corpus"))


@pytest.fixture(scope="module")
def parsed(corpus):
    return parse_corpus(corpus)


@pytest.fixture(scope="module")
def client(parsed, tmp_path_factory):
    c = open_client(tmp_path_factory.mktemp("chroma"))
    build_index(c, flatten(parsed), code_chunks(), FakeEmbedder())
    return c


def all_text(parsed) -> str:
    return "\n".join(c.text for _, chunks, _ in parsed for c in chunks)


# ── file metadata (§5) ──────────────────────────────────────────────────

@pytest.mark.parametrize("name, payer, doc_type, procedure", [
    ("aetna__coverage__knee.html", "AETNA", "coverage_policy", "knee_replacement"),
    ("aetna__coverage__spine-mri.html", "AETNA", "coverage_policy", "lumbar_mri"),
    ("cigna__coverage__hip.pdf", "CIGNA", "coverage_policy", "hip_replacement"),
    ("uhc__coverage__knee.pdf", "UHC", "coverage_policy", "knee_replacement"),
    ("aetna__manual.pdf", "AETNA", "payer_manual", "none"),
    ("cigna__manual__filing.html", "CIGNA", "payer_manual", "none"),
    ("uhc__manual.pdf", "UHC", "payer_manual", "none"),
    ("cms__manual__ch01-billing.pdf", "MEDICARE", "cms_manual", "none"),
    ("cms__manual__ch29-appeals.pdf", "MEDICARE", "cms_manual", "none"),
])
def test_doc_meta_from_filename(name, payer, doc_type, procedure):
    m = doc_meta(name)
    assert (m.payer.value, m.doc_type.value, m.procedure) == (payer, doc_type, procedure)


@pytest.mark.parametrize("bad", ["notes.pdf", "bcbs__manual.pdf", "aetna__coverage__shoulder.html",
                                 "aetna__brochure.pdf"])
def test_doc_meta_rejects_unknown_names(bad):
    with pytest.raises(ValueError):
        doc_meta(bad)


# ── section rules ───────────────────────────────────────────────────────

@pytest.mark.parametrize("heading, dropped", [
    ("References", True), ("References (CMM-311)", True), ("Reference", True), ("Bibliography", True),
    ("Table of Contents", True), ("Policy History/Revision Information", True),
    ("Transmittals for Chapter 1", True), ("Policy", False), ("Appeals", False),
    ("Referral requirements", False),
])
def test_dropped_headings(heading, dropped):
    assert is_dropped_heading(heading) is dropped


def test_dropping_a_heading_drops_its_subsections():
    b = SectionBuilder()
    b.heading(1, "Policy"); b.text("keep me")
    b.heading(1, "References"); b.text("drop 1")
    b.heading(2, "Journal articles"); b.text("drop 2")
    b.heading(1, "Codes"); b.text("keep too")
    sections = b.finish()
    assert [s.paragraphs for s in sections] == [["keep me"], ["keep too"]]
    assert b.dropped == ["References"]


def test_fold_small_sections_only_into_the_enclosing_section():
    big = Section(path=("Chapter",), paragraphs=["word " * 40], paragraph_pages=[1])
    label = Section(path=("Chapter", "Phone:"), paragraphs=["800-555-0100"], paragraph_pages=[1])
    other = Section(path=("Other chapter",), paragraphs=["tiny"], paragraph_pages=[2])
    out, folded = fold_small_sections([big, label, other], min_words=30)
    assert folded == 1
    assert [s.path for s in out] == [("Chapter",), ("Other chapter",)]      # never moved across chapters
    assert out[0].paragraphs[-2:] == ["Phone:", "800-555-0100"]             # nothing lost


# ── HTML parsing ────────────────────────────────────────────────────────

def test_aetna_keeps_policy_and_codes_drops_background_and_references(corpus):
    doc = parse_html(corpus / "aetna__coverage__knee.html")
    text = "\n".join(p for s in doc.sections for p in s.paragraphs)
    assert doc.title == "Aetna CPB 0660: Knee Arthroplasty"
    assert "12 weeks" in text and "27447" in text
    for marker in ("BACKGROUND_MARKER", "REFERENCES_MARKER", "TOC_MARKER", "SCRIPT_MARKER", "NAV_MARKER",
                   "HEADER_MARKER", "FOOTER_MARKER"):
        assert marker not in text, marker
    tops = {s.path[0] for s in doc.sections}
    assert tops == {"Policy", "Applicable CPT / HCPCS / ICD-10 Codes"}
    assert ("Policy", "Medical Necessity") in [s.path for s in doc.sections]


def test_cigna_page_drops_site_boilerplate_and_keeps_table_rows(corpus):
    doc = parse_html(corpus / "cigna__manual__filing.html")
    text = "\n".join(p for s in doc.sections for p in s.paragraphs)
    assert "BOILERPLATE_MARKER" not in text and "COOKIE_MARKER" not in text
    assert "A participating health care provider | 90 days after the date of service" in text
    assert ("When to File Your Claims", "Deadline Exceptions") in [s.path for s in doc.sections]


# ── PDF parsing ─────────────────────────────────────────────────────────

def test_pdf_headings_from_font_size_and_boldness(corpus):
    doc = parse_pdf(corpus / "cigna__coverage__knee.pdf")
    paths = [s.path for s in doc.sections]
    assert ("Total Knee Replacement Indications",) in paths
    assert ("Total Knee Replacement Indications", "Partial Knee Replacement") in paths   # 14pt < 20pt -> level 2
    assert doc.sections[0].page == 1


def test_running_chapter_header_is_removed_but_kept_as_page_title():
    from app.retrieval.parse_pdf import Line, remove_page_furniture
    heights = {p: 800.0 for p in range(1, 7)}
    chapters = {1: "Chapter 9: Protocols", 2: "Chapter 9: Protocols", 3: "Chapter 9: Protocols",
                4: "Chapter 10: Our claims process", 5: "Chapter 10: Our claims process",
                6: "Chapter 10: Our claims process"}
    lines = []
    for p, chapter in chapters.items():
        lines.append(Line(p, 0, 20, 30, chapter, 9, False))            # top margin, on 3 pages each
        lines.append(Line(p, 1, 400, 410, f"body text on page {p}", 10, False))
        lines.append(Line(p, 2, 770, 780, f"Page {p} of 6", 9, False))  # bottom margin, repeated
    kept, removed, titles = remove_page_furniture(lines, heights)
    assert [l.text for l in kept] == [f"body text on page {p}" for p in range(1, 7)]
    assert removed == 12
    assert titles == chapters                                            # page footers are not titles


def test_pdf_removes_repeated_footer_rotated_text_and_references(corpus):
    doc = parse_pdf(corpus / "cigna__coverage__knee.pdf")
    text = "\n".join(p for s in doc.sections for p in s.paragraphs)
    assert "FOOTER_MARKER" not in text and "Cool Springs" not in text
    assert "SIDEWAYS_MARKER" not in text
    assert "REFERENCES_MARKER" not in text
    assert doc.furniture_lines_removed >= 3
    assert "3 months of provider-directed non-surgical management" in text


@pytest.mark.parametrize("text, depth", [
    ("70 - Time Limitations for Filing Part A and Part B Claims", 1),
    ("70.7 - Exceptions Allowing Extension of Time Limit", 2),
    ("240.2 - Billing", 2),
    ("60.5- Coding That Results from Processing Noncovered Charges", 2),
    ("60.4.3 – Liability Considerations for Bundled Services", 3),
    ("1-800-353-1232 (TTY: 711).", None),          # phone number, not a section
    ("3-month grace period", None),
    ("24-Hour Nurse Line", None),
    ("A. Multiple Offices", None),
])
def test_numbered_heading_depth(text, depth):
    from app.retrieval.parse_pdf import numbered_depth
    assert numbered_depth(text) == depth


@pytest.mark.parametrize("text, ok", [
    ("70.7 - Exceptions Allowing Extension of Time Limit", True),
    ("claims and more", True),                     # Aetna writes real headings in lower case
    ("A. Multiple Offices", True),
    ("EXAMPLE 1:", True),
    ("and access", False),                         # tail of a wrapped heading
    ("than HH PPS).", False),
    ("hard copy disclosure reports.", False),       # end of a sentence
    ("ASC X12: January 1, 2012, Implementation ICD-10: Upon Implementation of ICD-", False),
    ("10; ASC X12: November 4, 2014)", False),     # unbalanced parenthesis
])
def test_reads_like_heading(text, ok):
    from app.retrieval.parse_pdf import reads_like_heading
    assert reads_like_heading(text) is ok


@pytest.mark.parametrize("text", ["• Paper claims", "o Cigna Healthcare medical directors will not conduct",
                                  "– Unlisted medical/surgical CPT", "- Experimental services",
                                  "1. Preclaim review and preparation", "2) Claim submissions",
                                  " Paper claims"])
def test_bullet_and_list_lines_are_never_headings(text):
    from app.retrieval.parse_pdf import FontProfile, Line, _is_heading_style
    fonts = FontProfile(body=12.0, large_heading_sizes=frozenset({16.0}))
    for size, bold in [(16.0, False), (12.0, True), (16.0, True)]:
        assert not _is_heading_style(Line(1, 0, 100, 110, text, size, bold), fonts, shares_row=False)
    assert _is_heading_style(Line(1, 0, 100, 110, "Paper claims", 12.0, True), fonts, shares_row=False)


def test_numbered_manual_sections_nest_by_number_not_by_font(tmp_path):
    """
    Reproduces the CMS chapter 1 layout that broke the citations in stage 3:
    a 16pt example caption at the end of §50, then 14pt §70; a 16pt bullet line
    inside §70, then §70.7; a bold sentence tail that is not a heading.
    """
    from tests.retrieval_fixtures import FILLER, _pdf
    path = tmp_path / "cms__manual__ch01-billing.pdf"
    _pdf(path, [
        [("h", 22, "Medicare Claims Processing Manual"), ("h", 18, "Chapter 1 - General Billing Requirements"),
         ("h", 14, "50 - Leave of Absence Billing"), ("p", "Leave of absence days are billed as follows. " + FILLER),
         ("h", 16, "Leave of Absence Carve-Out Example"), ("p", "CARVE_OUT_MARKER " + FILLER * 2)],
        [("h", 14, "70 - Time Limitations for Filing Part A and Part B Claims"),
         ("p", "FILING_LIMIT_MARKER Claims must be filed within 12 months of the date of service. " + FILLER),
         ("h", 16, "• Home health Requests for Anticipated Payment (RAPs) - Since by regulation"),
         ("p", "RAP_MARKER a RAP is not a claim. " + FILLER),
         ("h", 14, "hard copy disclosure reports."),
         ("h", 14, "70.7 - Exceptions Allowing Extension of Time Limit"),
         ("p", "EXCEPTIONS_MARKER The time limit may be extended for an administrative error. " + FILLER)],
    ])
    doc = parse_pdf(path)
    frame = ("Medicare Claims Processing Manual", "Chapter 1 - General Billing Requirements")
    s70 = frame + ("70 - Time Limitations for Filing Part A and Part B Claims",)
    by_marker = {m: s.path for s in doc.sections for p in s.paragraphs
                 for m in ("CARVE_OUT_MARKER", "FILING_LIMIT_MARKER", "RAP_MARKER", "EXCEPTIONS_MARKER") if m in p}
    assert by_marker["CARVE_OUT_MARKER"] == frame + ("50 - Leave of Absence Billing",
                                                     "Leave of Absence Carve-Out Example")
    assert by_marker["FILING_LIMIT_MARKER"] == s70                     # not under the §50 example caption
    assert by_marker["RAP_MARKER"] == s70                              # the bullet stays in §70's text
    assert by_marker["EXCEPTIONS_MARKER"] == s70 + ("70.7 - Exceptions Allowing Extension of Time Limit",)
    # (base-14 Helvetica writes "•" as "·" (U+00B7); both are bullet characters)
    assert not any(part[0] in "•·" or part.endswith(".") for s in doc.sections for part in s.path)
    text = "\n".join(p for s in doc.sections for p in s.paragraphs)
    assert "Home health Requests" in text and "hard copy disclosure reports." in text    # nothing lost


def test_numbered_levels_follow_real_ancestors():
    """Levels as SectionBuilder sees them: a lower level pops everything at or below it."""
    from app.retrieval.parse_pdf import Line, _NumberedLevels
    def h(text, size=14.0):
        return Line(1, 0, 0, 10, text, size, True)
    rank = {22.0: 1, 18.0: 2, 16.0: 3, 14.0: 4, 12.0: 5}
    levels = _NumberedLevels(rank, [h("Manual", 22.0), h("Chapter 1 - Billing", 18.0), h("10 - Jurisdiction"),
                                    h("70 - Time Limitations")])
    assert levels.frame_sizes == {22.0, 18.0} and levels.base == 2
    assert levels.level(22.0, "Manual") == 1
    assert levels.level(18.0, "Chapter 1 - Billing") == 2
    assert levels.level(14.0, "80 - Timeliness") == 3
    assert levels.level(14.0, "80.3 - Other Claims") == 4
    assert levels.level(14.0, "80.3.2.1 - Data Elements") == 5        # parent 80.3.2 missing: still under 80.3
    assert levels.level(12.0, "1 - Paper Claims") == 5 + 5             # list item, nested like an unnumbered heading
    assert levels.level(16.0, "Example") == 5 + 3                      # unnumbered: under the open section
    assert levels.level(14.0, "80.5 - Do Not Forward") == 4            # sibling of 80.3, under 80
    assert levels.level(14.0, "90 - Next Section") == 3
    assert levels.level(18.0, "Exhibits") == 2                         # frame size: ends the numbered part


def test_wrapped_numbered_heading_line_may_end_with_comma_and_exceed_15_words():
    from app.retrieval.parse_pdf import FontProfile, Line, _is_heading_style
    fonts = FontProfile(body=12.0, large_heading_sizes=frozenset({14.0}))
    for text in ["40.4 - Payment for Services Furnished After Termination, Expiration,",
                 "240 - Time Limits for Filing Appeals & Good Cause for Extension of the Time Limit"]:
        assert _is_heading_style(Line(1, 0, 0, 10, text, 14.0, True), fonts, shares_row=False)
    assert not _is_heading_style(Line(1, 0, 0, 10, "Payment for Services Furnished After Termination,",
                                      14.0, True), fonts, shares_row=False)


def test_fold_small_sections_never_folds_a_kept_heading():
    big = Section(path=("70 - Time Limitations",), paragraphs=["word " * 40], paragraph_pages=[1])
    sub = Section(path=("70 - Time Limitations", "70.2 - Definition of a Claim"), paragraphs=["short"],
                  paragraph_pages=[1])
    out, folded = fold_small_sections([big, sub], min_words=30, keep=lambda h: h.startswith("70.2"))
    assert folded == 0 and [s.path for s in out] == [big.path, sub.path]


# ── chunking ────────────────────────────────────────────────────────────

def test_short_section_is_one_chunk_with_breadcrumb(corpus):
    chunks, _ = chunk_document(parse_html(corpus / "aetna__coverage__knee.html"))
    nec = [c for c in chunks if c.metadata["section"] == "Policy > Medical Necessity"]
    assert len(nec) == 1
    assert nec[0].text.startswith("Aetna CPB 0660: Knee Arthroplasty > Policy > Medical Necessity\n\n")


def test_long_section_split_on_paragraphs_with_overlap_and_limits():
    paragraphs = [f"Paragraph {i} " + "alpha " * 95 + "end." for i in range(12)]     # ~1,170 words
    chunks = split_section(Section(path=("A",), paragraphs=paragraphs, paragraph_pages=[1] * 12))
    assert len(chunks) >= 3
    for body, new_words, _ in chunks:
        assert new_words <= chunker.TARGET_WORDS
        assert len(body.split()) <= chunker.MAX_WORDS
    # the second chunk starts with the last ~50 words of the first
    first_tail = " ".join(chunks[0][0].split()[-chunker.OVERLAP_WORDS:])
    assert chunks[1][0].startswith("... " + first_tail)
    # every paragraph appears whole in some chunk (split only on paragraph boundaries)
    for p in paragraphs:
        assert any(p in body for body, _, _ in chunks)


def test_giant_paragraph_without_sentences_is_split_on_words():
    chunks = split_section(Section(path=("Codes",), paragraphs=["27447 " * 1200], paragraph_pages=[None]))
    assert all(n <= chunker.TARGET_WORDS for _, n, _ in chunks)
    assert sum(n for _, n, _ in chunks) == 1200


def test_chunks_never_cross_sections(parsed):
    for doc, chunks, _ in parsed:
        bodies = {}
        for s in doc.sections:            # two sections can share a label (same heading twice): join them
            bodies[chunker.section_label(s)] = bodies.get(chunker.section_label(s), "") + "\n" + "\n".join(s.paragraphs)
        for c in chunks:
            body = c.text.split("\n\n", 1)[1]
            new_text = body.split("\n", 1)[1] if body.startswith("... ") else body
            for line in new_text.split("\n"):
                assert line in bodies[c.metadata["section"]]


def test_chunk_metadata_complete_and_ids_unique(parsed):
    chunks = flatten(parsed)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        for key in ("payer", "doc_type", "procedure", "source_file", "title", "section", "chunk_id"):
            assert c.metadata[key] not in (None, ""), (c.chunk_id, key)
        assert ("page" in c.metadata) == c.metadata["source_file"].endswith(".pdf")
        assert c.metadata["payer"] == doc_meta(c.metadata["source_file"]).payer.value


def test_code_chunks_use_official_description_never_the_note():
    codes = {c.metadata["carc_code"]: c for c in code_chunks()}
    assert codes["29"].text.startswith("CARC 29: ")
    assert all(c.metadata["payer"] == "ALL" and c.metadata["doc_type"] == "code_reference" for c in codes.values())
    from app.core.carc import carc_table
    notes = [e.internal_note for e in carc_table().values() if e.internal_note]
    assert notes, "the JSON has notes; this test must check them"
    for c in codes.values():
        assert not any(n in c.text for n in notes)


# ── search pieces ───────────────────────────────────────────────────────

def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
    assert max(scores, key=scores.get) == "a"            # 1/61 + 1/62 beats c (1/63 + 1/61)
    assert scores["d"] == pytest.approx(1 / 63)


def test_tokenizer_keeps_codes_whole():
    assert tokenize("CPT 27447 and dx M17.11, RARC N290") == ["cpt", "27447", "dx", "m17.11", "rarc", "n290"]


def test_where_filter_shape():
    w = build_where(Payer.AETNA, DocType.COVERAGE_POLICY, "knee_replacement")
    assert w == {"$and": [{"payer": {"$in": ["AETNA", "ALL"]}}, {"doc_type": "coverage_policy"},
                          {"procedure": "knee_replacement"}]}
    assert len(build_where(Payer.CIGNA, DocType.PAYER_MANUAL, "knee_replacement")["$and"]) == 2


def test_keyword_query_includes_codes():
    q = keyword_query(QueryTemplate.NECESSITY_CRITERIA, ["27447", "50"])
    assert q.startswith("27447 50 ")


# ── retrieval on the tiny index ─────────────────────────────────────────

def _retriever(client, **kw):
    return Retriever(client, FakeEmbedder(), kw.pop("reranker", FakeReranker()), **kw)


def test_filter_first_no_chunk_crosses_payers(client):
    r = _retriever(client, min_score=-100)          # keep everything that was retrieved
    for payer in (Payer.AETNA, Payer.CIGNA, Payer.UHC, Payer.MEDICARE):
        for category in DenialCategory:
            res = r.retrieve(RetrievalRequest(category, payer, cpt="27447", diagnosis="M17.11", carc="50"))
            for t in res.tasks:
                for c in t.candidates:
                    assert c.metadata["payer"] in (payer.value, "ALL")
                    assert c.metadata["doc_type"] == t.task.doc_type.value


def test_coverage_search_is_filtered_to_the_procedure_family(client):
    r = _retriever(client, min_score=-100)
    res = r.retrieve(RetrievalRequest(DenialCategory.MEDICAL_NECESSITY, Payer.AETNA, cpt="27447",
                                      diagnosis="M17.11", carc="50"))
    coverage = res.tasks[0]
    assert coverage.task.doc_type == DocType.COVERAGE_POLICY
    assert coverage.candidates and all(c.metadata["procedure"] == "knee_replacement" for c in coverage.candidates)
    assert all("hip" not in c.metadata["source_file"] for c in coverage.candidates)


def test_cpt_without_family_skips_coverage_search(client):
    res = _retriever(client).retrieve(RetrievalRequest(DenialCategory.MEDICAL_NECESSITY, Payer.AETNA, cpt="99213"))
    assert res.tasks[0].status == "no_procedure_family"
    assert res.tasks[0].where is None and not res.tasks[0].candidates


def test_task_without_documents_returns_nothing_and_is_dropped(client):
    # Aetna claim, timely filing -> second task searches cms_manual, which has no Aetna/ALL documents.
    res = _retriever(client, min_score=-100).retrieve(
        RetrievalRequest(DenialCategory.TIMELY_FILING, Payer.AETNA, cpt="27447", carc="29"))
    cms = [t for t in res.tasks if t.task.doc_type == DocType.CMS_MANUAL][0]
    assert cms.status == "no_documents" and cms.subset_size == 0
    kept = [c for _, chunks in res.sections() for c in chunks]
    assert kept and all(c.metadata["doc_type"] == "payer_manual" for c in kept)


def test_medicare_timely_filing_searches_cms_manual_with_filing_query(client):
    """After the stage-3 review: the cms_manual task uses FILING and finds the claim filing limit."""
    res = _retriever(client, min_score=-100).retrieve(
        RetrievalRequest(DenialCategory.TIMELY_FILING, Payer.MEDICARE, cpt="97140", carc="29"))
    manual, cms = res.tasks
    assert manual.status == "no_documents"                     # Medicare has no payer manual
    assert cms.task.template == QueryTemplate.FILING and cms.status == "ok"
    assert "12 months" in cms.kept[0].text


def test_threshold_never_pads_with_weak_chunks(client):
    res = _retriever(client, reranker=FakeReranker(offset=1000)).retrieve(
        RetrievalRequest(DenialCategory.TIMELY_FILING, Payer.CIGNA, carc="29"))
    manual = res.tasks[0]
    assert manual.candidates and not manual.kept
    assert manual.status == "below_threshold"
    assert manual.message == "No specific guidance found in Cigna's documents (payer_manual)."
    assert res.sections() == [] and res.messages() == [manual.message]


def test_quota_per_task(client):
    # The tiny corpus has only 3 UHC manual chunks, so test the quota with 1; the default is 3.
    assert Retriever.__init__.__kwdefaults__["per_task"] == 3
    res = _retriever(client, min_score=-100, per_task=1).retrieve(RetrievalRequest(DenialCategory.OTHER, Payer.UHC))
    assert [len(t.kept) for t in res.tasks] == [1]
    assert len(res.tasks[0].candidates) == 3        # there was more to choose from; the best one was kept
    assert res.tasks[0].kept[0] is res.tasks[0].candidates[0]


def test_each_task_reranked_against_its_own_query(client):
    rr = FakeReranker()
    res = _retriever(client, reranker=rr, min_score=-100).retrieve(
        RetrievalRequest(DenialCategory.MEDICAL_NECESSITY, Payer.AETNA, cpt="27447", diagnosis="M17.11"))
    ran = [t for t in res.tasks if t.candidates]
    assert [q for q, _ in rr.calls] == [t.query for t in ran]
    for (q, texts), t in zip(rr.calls, ran):
        assert set(texts) == {c.text for c in t.candidates}


def test_bm25_ranks_exact_cpt_code_first(client):
    r = _retriever(client, min_score=-100)
    res = r.retrieve(RetrievalRequest(DenialCategory.MEDICAL_NECESSITY, Payer.CIGNA, cpt="27447"))
    coverage = res.tasks[0]
    by_bm25 = sorted((c for c in coverage.candidates if c.bm25_rank), key=lambda c: c.bm25_rank)
    assert "27447" in by_bm25[0].text and "Total Knee Replacement Indications" in by_bm25[0].text


def test_source_ids_and_labels(client):
    res = _retriever(client, min_score=-100).retrieve(
        RetrievalRequest(DenialCategory.MEDICAL_NECESSITY, Payer.AETNA, cpt="27447", diagnosis="M17.11"))
    ids = [c.source_id for _, chunks in res.sections() for c in chunks]
    assert ids == [f"S{i}" for i in range(1, len(ids) + 1)]
    labels = [label for label, _ in res.sections()]
    assert labels[0] == "CLINICAL CRITERIA (Aetna CPB 0660: Knee Arthroplasty)"
    assert any(label.startswith("APPEAL PROCESS (") for label in labels)
    ctx = res.format_context()
    assert ctx.startswith("=== CLINICAL CRITERIA") and "[S1] (Aetna CPB 0660" in ctx


def test_retrieval_request_from_claim_row():
    req = RetrievalRequest.from_row({"payer": "CIGNA", "carc": "16", "cpt": "27447", "rarcs": "N290,M76",
                                     "principal_diagnosis": "M17.11"})
    assert req.category == DenialCategory.MISSING_INFORMATION
    assert req.codes == ["27447", "16", "N290", "M76"]


def test_codes_collection_search(client):
    hits = _retriever(client).search_codes("The time limit for filing has expired.", k=5)
    assert len(hits) == 5 and hits[0][0] == "29"
    assert all(text.startswith("CARC ") for _, text, _ in hits)


class _BlindEmbedder(FakeEmbedder):
    """Every query embeds as the same unrelated text, so the dense half ranks codes arbitrarily."""

    def embed_query(self, text: str):
        return self._vec("zebra quantum marmalade")


def test_codes_search_keyword_half_finds_what_the_dense_half_misses(client):
    # The codes search is hybrid (dense + BM25, RRF), like the policy search.
    dense_only = client.get_collection("codes").query(
        query_embeddings=[_BlindEmbedder().embed_query("x")], n_results=5, include=["metadatas"])
    assert "29" not in [m["carc_code"] for m in dense_only["metadatas"][0]]
    hits = Retriever(client, _BlindEmbedder(), FakeReranker()).search_codes(
        "the claim was received after the filing deadline", k=5)
    assert "29" in [code for code, _, _ in hits]
    assert [s for _, _, s in hits] == sorted((s for _, _, s in hits), reverse=True)      # RRF scores, best first
