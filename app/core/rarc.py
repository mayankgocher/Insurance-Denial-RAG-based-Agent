"""
RARC table (CLAUDE.md §6.3): remark code -> meaning and the 837 field it points at.

Small and hand-written on purpose: these are the only remark codes the
missing-information check knows how to verify. Any other RARC means the
check cannot tell which field to look at, so the verdict is human review.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class RarcEntry:
    code: str
    description: str
    claim_field: str     # ClaimHeader837 attribute the remark refers to

    def citable_text(self) -> str:
        return f"RARC {self.code}: {self.description}"


RARC_TABLE: Dict[str, RarcEntry] = {
    "N290": RarcEntry("N290", "Missing/incomplete/invalid rendering provider primary identifier.",
                      "ec_RendProvNPI"),
    "M76": RarcEntry("M76", "Missing/incomplete/invalid diagnosis or condition.",
                     "ec_PrincipalDiagnosis"),
}


def get_rarc(code: str) -> Optional[RarcEntry]:
    return RARC_TABLE.get((code or "").strip().upper())


def split_rarcs(remark_codes: Optional[str]) -> List[str]:
    """The 835 stores remark codes as one string ('N290' or 'N290,M76'). Split and clean it."""
    if not remark_codes:
        return []
    parts = remark_codes.replace(";", ",").replace(" ", ",").split(",")
    return [p.strip().upper() for p in parts if p.strip()]
