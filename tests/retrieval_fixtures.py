"""
A tiny corpus and fake models for the offline retrieval tests.

The files are written to a temp folder at test time (the PDFs are drawn with
PyMuPDF), so nothing binary is committed and the real models are never
downloaded. Marker words (BACKGROUND_MARKER, ...) make "was this dropped?"
checks exact.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import List, Sequence

import pymupdf

FILLER = ("The provider must keep complete records in the medical chart and send them on request. "
          "Reviews use the documentation that was available when the service was performed. ")

AETNA_KNEE_HTML = """<html><head><title>Knee Arthroplasty | Aetna</title><script>var SCRIPT_MARKER = 1;</script>
<style>.x{color:red}</style></head><body>
<nav>NAV_MARKER Home Providers</nav><header>HEADER_MARKER Aetna</header>
<h1>Knee Arthroplasty</h1><p>Number:&nbsp;0660</p>
<h2>Table Of Contents</h2><p>TOC_MARKER Policy Background References</p>
<h2>Policy</h2>
<h3>Medical Necessity</h3>
<p>Total knee arthroplasty (CPT 27447) is considered medically necessary when the member has at least 12 weeks
of conservative therapy, with at least half of that conservative therapy consisting of formal physical therapy.</p>
<h3>Additional Note</h3><p>If member is diabetic, HbA1c should be below 8 percent before surgery.</p>
<h2>Applicable CPT / HCPCS / ICD-10 Codes</h2>
<h3>CPT codes covered if selection criteria are met :</h3>
<table><tr><td>27447</td><td>Total knee arthroplasty</td></tr><tr><td>27446</td><td>Partial knee</td></tr></table>
<h2>Background</h2><p>BACKGROUND_MARKER a long literature review of knee replacement studies.</p>
<h3>Robotic versus conventional</h3><p>BACKGROUND_MARKER more studies.</p>
<h2>References</h2><p>REFERENCES_MARKER Smith J. Knee outcomes. 2020.</p>
<footer>FOOTER_MARKER copyright</footer></body></html>"""

AETNA_HIP_HTML = """<html><body><h1>Hip Arthroplasty</h1><p>Number: 0287</p>
<h2>Policy</h2><h3>Medical Necessity</h3>
<p>Total hip arthroplasty (CPT 27130) is considered medically necessary after conservative therapy of
at least 12 weeks for osteoarthritis of the hip.</p></body></html>"""

CIGNA_FILING_HTML = """<html><body><header>HEADER_MARKER</header><main>
<h1>Claims Submission, Payments, and Filing</h1><p>Learn how to file claims.</p>
<h2>Interested in getting credentialed?</h2><p>BOILERPLATE_MARKER join our network</p>
<h2>When to File Your Claims</h2>
<table><tr><th>If you are...</th><th>submit by...</th></tr>
<tr><td>A participating health care provider</td><td>90 days after the date of service</td></tr></table>
<h3>Deadline Exceptions</h3><ul><li>Applicable law requires a longer filing period</li>
<li>In Coordination of Benefits situations, timely filing is determined from the primary EOB</li></ul>
<h2>Related Resources</h2><p>BOILERPLATE_MARKER links</p>
</main><div>COOKIE_MARKER outside main</div></body></html>"""


def _pdf(path: Path, pages: List[List[tuple]], footer: str = "", rotated: str = "") -> None:
    """
    pages: list of pages, each a list of ("h", size, text) headings or ("p", text) paragraphs.
    Headings use Helvetica-Bold, paragraphs Helvetica 10pt in a text box.
    """
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=612, height=792)
        y = 72
        for item in items:
            if item[0] == "h":
                _, size, text = item
                page.insert_text((72, y + size), text, fontsize=size, fontname="hebo")
                y += size + 14
            else:
                text = item[1]
                rect = pymupdf.Rect(72, y, 540, y + 300)
                spare = page.insert_textbox(rect, text, fontsize=10, fontname="helv")
                used = 300 - spare if spare >= 0 else 300
                y += used + 14
        if footer:
            page.insert_text((72, 770), footer, fontsize=8, fontname="helv")
        if rotated:
            page.insert_text((580, 500), rotated, fontsize=14, fontname="hebo", rotate=90)
    doc.save(str(path))


def write_tiny_corpus(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "aetna__coverage__knee.html").write_text(AETNA_KNEE_HTML, encoding="utf-8")
    (root / "aetna__coverage__hip.html").write_text(AETNA_HIP_HTML, encoding="utf-8")
    (root / "cigna__manual__filing.html").write_text(CIGNA_FILING_HTML, encoding="utf-8")

    _pdf(root / "cigna__coverage__knee.pdf", [
        [("h", 20, "Total Knee Replacement Indications"),
         ("p", "Total knee replacement (CPT 27447) is considered medically necessary when there has been at least "
               "3 months of provider-directed non-surgical management, such as physical therapy or injections. "
               + FILLER)],
        [("h", 14, "Partial Knee Replacement"),
         ("p", "Partial knee replacement (CPT 27446) is considered medically necessary for single compartment "
               "disease after failed non-surgical management. " + FILLER)],
        [("h", 20, "References (CMM-311)"), ("p", "REFERENCES_MARKER Jones A. Arthroplasty. 2019. " + FILLER)],
    ], footer="730 Cool Springs Blvd, Franklin, TN 37067 FOOTER_MARKER", rotated="SIDEWAYS_MARKER Knee")

    _pdf(root / "uhc__manual.pdf", [
        [("h", 16, "Timely filing"),
         ("p", "Claims must be filed within the timely filing limit stated in your Participation Agreement. "
               "UHC_FILING_MARKER " + FILLER)],
        [("h", 16, "Duplicate claims"),
         ("p", "Do not resubmit a claim that is still in process; a resubmitted claim is denied as a duplicate. "
               "Use claim frequency code 7 for a replacement claim. " + FILLER)],
        [("h", 16, "Appeals"),
         ("p", "You may appeal a denied claim within 12 months of the original determination. " + FILLER)],
    ], footer="UnitedHealthcare Administrative Guide FOOTER_MARKER")

    _pdf(root / "cms__manual__ch01-billing.pdf", [
        [("h", 14, "70 - Time Limitations for Filing Part B Claims"),
         ("p", "Claims must be filed no later than 12 months, or 1 calendar year, after the date of service. "
               "Good cause exceptions apply for administrative error. " + FILLER)],
    ])

    _pdf(root / "aetna__manual.pdf", [
        [("h", 16, "Claim submission"),
         ("p", "Submit claims electronically. Corrected claims use frequency code 7 and the original claim "
               "number. " + FILLER)],
        [("h", 16, "Appeals and disputes"),
         ("p", "To appeal a denied claim, send a written request with the supporting documentation. " + FILLER)],
    ])
    return root


# ── fake models ─────────────────────────────────────────────────────────

def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class FakeEmbedder:
    """Hashed bag of words, L2-normalised. Similar wording -> similar vectors; no download."""

    dim = 256

    def _vec(self, text: str) -> List[float]:
        v = [0.0] * self.dim
        for tok in _tokens(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


class FakeReranker:
    """Score = distinct query words found in the text, minus `offset`. Records every call."""

    def __init__(self, offset: float = 3.0) -> None:
        self.offset = offset
        self.calls: List[tuple] = []

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        self.calls.append((query, list(texts)))
        q = set(_tokens(query))
        return [len(q & set(_tokens(t))) - self.offset for t in texts]
