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
