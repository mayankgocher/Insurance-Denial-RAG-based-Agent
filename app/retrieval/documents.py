"""
Corpus file metadata and the shared `Section` type (CLAUDE.md §5).

Metadata comes from the filename, `payer__doctype__part.ext`, so the corpus
files never have to be renamed or edited. The mapping is a plain table so it
can be read and tested on its own.

A parser turns one file into a list of `Section`s: a heading path plus the
paragraphs under it. The chunker then works inside one section at a time,
which is how "never merge across sections" is guaranteed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from app.core.enums import DocType, Payer, ProcedureFamily

PAYER_SEGMENT = {"aetna": Payer.AETNA, "cigna": Payer.CIGNA, "uhc": Payer.UHC, "cms": Payer.MEDICARE}

# Coverage-policy "part" segment -> procedure family. Manual parts are labels only.
PROCEDURE_SEGMENT = {
    "knee": ProcedureFamily.KNEE_REPLACEMENT,
    "hip": ProcedureFamily.HIP_REPLACEMENT,
    "spine-mri": ProcedureFamily.LUMBAR_MRI,
}

PAYER_DISPLAY = {Payer.AETNA: "Aetna", Payer.CIGNA: "Cigna", Payer.UHC: "UnitedHealthcare",
                 Payer.MEDICARE: "Medicare (CMS)", Payer.ALL: "All payers"}

NO_PROCEDURE = "none"          # Chroma metadata cannot hold None


@dataclass(frozen=True)
class DocMeta:
    source_file: str
    payer: Payer
    doc_type: DocType
    procedure: str             # a ProcedureFamily value, or "none"
    part: Optional[str]        # the raw third filename segment (e.g. "filing"), if any


def doc_meta(path: Path | str) -> DocMeta:
    """
    Metadata for one corpus file, from its name alone.

    Raises ValueError on a name that does not follow the convention, so a
    stray file is noticed instead of being indexed with wrong metadata.
    """
    p = Path(path)
    segments = p.stem.split("__")
    if len(segments) not in (2, 3) or segments[0] not in PAYER_SEGMENT:
        raise ValueError(f"corpus file name does not match payer__doctype__part: {p.name}")
    payer = PAYER_SEGMENT[segments[0]]
    part = segments[2] if len(segments) == 3 else None
    kind = segments[1]
    if kind == "coverage":
        if part not in PROCEDURE_SEGMENT:
            raise ValueError(f"coverage file without a known procedure part: {p.name}")
        return DocMeta(p.name, payer, DocType.COVERAGE_POLICY, PROCEDURE_SEGMENT[part].value, part)
    if kind == "manual":
        doc_type = DocType.CMS_MANUAL if payer == Payer.MEDICARE else DocType.PAYER_MANUAL
        return DocMeta(p.name, payer, doc_type, NO_PROCEDURE, part)
    raise ValueError(f"unknown doctype segment {kind!r} in {p.name}")


@dataclass
class Section:
    """
    One section of a parsed document.

    `path` is the heading trail below the document title, e.g.
    ("Policy", "Medical Necessity"). An empty path means text that came
    before the first heading. `page` is the PDF page (1-based) where the
    section's text starts; None for HTML.
    """

    path: Tuple[str, ...]
    paragraphs: List[str] = field(default_factory=list)
    page: Optional[int] = None
    paragraph_pages: List[Optional[int]] = field(default_factory=list)

    def add(self, text: str, page: Optional[int] = None) -> None:
        text = " ".join(text.split())
        if not text:
            return
        if self.page is None:
            self.page = page
        self.paragraphs.append(text)
        self.paragraph_pages.append(page)

    @property
    def words(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs)


@dataclass
class ParsedDocument:
    meta: DocMeta
    title: str                 # e.g. "Aetna CPB 0660: Knee Arthroplasty"
    sections: List[Section]
    headings_detected: int     # 0 -> chunks are cited by page only
    dropped_sections: List[str] = field(default_factory=list)   # for the ingestion log
    furniture_lines_removed: int = 0                            # repeated PDF headers/footers
    labels_folded: int = 0                                      # PDF "headings" kept as inline labels
