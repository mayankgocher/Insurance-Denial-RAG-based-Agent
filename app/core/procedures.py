"""
Procedure and diagnosis tables (CLAUDE.md §6.4).

The plain-text descriptions are our own wording: official CPT descriptors
are AMA-copyrighted, so they are not reproduced here.

These sets must match `app/data/synthetic_generator.py` exactly, because the
history check (stage 2) recomputes what the generator built. The unit tests
compare them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional

from app.core.enums import ProcedureFamily


@dataclass(frozen=True)
class ProcedureInfo:
    cpt: str
    family: Optional[ProcedureFamily]   # None -> no coverage policy search for this service
    text: str                           # used in retrieval queries and UI labels


_F = ProcedureFamily
PROCEDURES: Dict[str, ProcedureInfo] = {p.cpt: p for p in [
    ProcedureInfo("27447", _F.KNEE_REPLACEMENT, "total knee replacement (knee arthroplasty)"),
    ProcedureInfo("27446", _F.KNEE_REPLACEMENT, "partial knee replacement (unicompartmental knee arthroplasty)"),
    ProcedureInfo("27130", _F.HIP_REPLACEMENT, "total hip replacement (hip arthroplasty)"),
    ProcedureInfo("27125", _F.HIP_REPLACEMENT, "partial hip replacement (hemiarthroplasty)"),
    ProcedureInfo("27132", _F.HIP_REPLACEMENT, "conversion to total hip replacement"),
    ProcedureInfo("72148", _F.LUMBAR_MRI, "MRI of the lower spine without contrast"),
    ProcedureInfo("72149", _F.LUMBAR_MRI, "MRI of the lower spine with contrast"),
    ProcedureInfo("72158", _F.LUMBAR_MRI, "MRI of the lower spine without and with contrast"),
    ProcedureInfo("99213", None, "office visit"),
    ProcedureInfo("99214", None, "office visit"),
    ProcedureInfo("97110", None, "physical therapy, therapeutic exercise"),
    ProcedureInfo("97140", None, "physical therapy, manual therapy"),
    ProcedureInfo("97161", None, "physical therapy evaluation"),
    ProcedureInfo("20610", None, "major joint injection"),
    ProcedureInfo("80053", None, "lab test"),
    ProcedureInfo("36415", None, "lab test"),
    ProcedureInfo("83036", None, "lab test"),
]}

# Diagnosis families used by the history check: a conservative-care visit
# only counts toward a procedure if its diagnosis is in the same family.
DIAGNOSIS_FAMILIES: Dict[ProcedureFamily, FrozenSet[str]] = {
    _F.KNEE_REPLACEMENT: frozenset({"M17.11", "M17.12", "M17.0"}),
    _F.HIP_REPLACEMENT: frozenset({"M16.11", "M16.12", "M16.0"}),
    _F.LUMBAR_MRI: frozenset({"M54.50", "M54.59", "M51.16", "M54.16"}),
}

DIAGNOSIS_TEXT: Dict[ProcedureFamily, str] = {
    _F.KNEE_REPLACEMENT: "osteoarthritis of the knee",
    _F.HIP_REPLACEMENT: "osteoarthritis of the hip",
    _F.LUMBAR_MRI: "low back pain / lumbar radiculopathy",
}

# Services that count as conservative (non-surgical) care, and the subset
# that counts as *formal* physical therapy (Aetna's "at least half formal PT").
CONSERVATIVE_CARE_CPTS: FrozenSet[str] = frozenset({"97110", "97140", "97161", "20610", "99213", "99214"})
FORMAL_PT_CPTS: FrozenSet[str] = frozenset({"97110", "97140"})

# Sibling procedures (stage 4, procedure match). A coverage policy covers
# several related procedures with near-identical wording: Cigna's partial-knee
# section asks for the same "three (3) months" of non-surgical care as its
# total-knee section. A threshold extracted for CPT X must not come from a
# section about one of these siblings. Matched (case-insensitive) against the
# first two heading levels of the cited chunk's section path, where Cigna and
# eviCore name the procedure ("Partial Knee Replacement > Partial Knee
# Replacement Indications"). Sections that mix procedures under one heading
# (Aetna's "Policy > Medical Necessity") pass this check; there the prompt's
# instruction to use only the matching procedure's criteria is the guard.
_KNEE_OTHERS = ("revision of knee", "liner exchange", "patella")
_HIP_OTHERS = ("resurfacing", "revision of hip", "liner exchange", "salvage")
SIBLING_SECTION_TERMS: Dict[str, tuple] = {
    "27447": ("partial knee", "unicompartmental") + _KNEE_OTHERS,
    "27446": ("total knee",) + _KNEE_OTHERS,
    "27130": ("partial hip", "hemiarthroplasty") + _HIP_OTHERS,
    "27125": ("total hip",) + _HIP_OTHERS,
    "27132": ("partial hip", "hemiarthroplasty", "resurfacing", "liner exchange", "salvage"),
    "72148": ("cervical", "thoracic"),
    "72149": ("cervical", "thoracic"),
    "72158": ("cervical", "thoracic"),
}


def other_procedure_in_section(cpt: str, section_path: str) -> Optional[str]:
    """The sibling term found in the top of `section_path`, or None if the section may be for `cpt`."""
    top = " > ".join(section_path.split(" > ")[:2]).lower()
    return next((t for t in SIBLING_SECTION_TERMS.get((cpt or "").strip(), ()) if t in top), None)


# Used in queries when a code is not in our tables. Generic on purpose: we
# do not guess what an unknown code means.
UNKNOWN_PROCEDURE_TEXT = "the billed service"
UNKNOWN_DIAGNOSIS_TEXT = "the documented condition"


def get_procedure(cpt: str) -> Optional[ProcedureInfo]:
    return PROCEDURES.get((cpt or "").strip())


def family_for_cpt(cpt: str) -> Optional[ProcedureFamily]:
    """CPT -> procedure family, or None (no family -> no coverage-policy search)."""
    info = get_procedure(cpt)
    return info.family if info else None


def procedure_text(cpt: str) -> str:
    info = get_procedure(cpt)
    return info.text if info else UNKNOWN_PROCEDURE_TEXT


def family_for_diagnosis(dx: str) -> Optional[ProcedureFamily]:
    dx = (dx or "").strip().upper()
    for family, codes in DIAGNOSIS_FAMILIES.items():
        if dx in codes:
            return family
    return None


def diagnosis_text(dx: str) -> str:
    family = family_for_diagnosis(dx)
    return DIAGNOSIS_TEXT[family] if family else UNKNOWN_DIAGNOSIS_TEXT
