"""
Missing information check (CARC 16).

Facts: each RARC on the claim, the 837 field it points at (CLAUDE.md §6.3),
and whether that field is empty.

Verdict:
  any known RARC whose field is empty         -> valid_denial (send a corrected claim)
  every RARC known and its field populated    -> probable_payer_error
  no RARC, or an unknown RARC we cannot check -> needs_human_review

The last rule covers mixes: if one RARC points at a populated field but
another is unknown, the unknown one might name a field that really is
missing, so the check does not call it a payer error.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.checks.types import MissingInfoFacts, RarcFieldStatus, VerdictResult
from app.core.enums import DenialCategory, Verdict
from app.core.rarc import get_rarc, split_rarcs


def gather(row: Mapping[str, Any]) -> MissingInfoFacts:
    """Reads the field from the raw 837 header, so it works for any field the RARC table names."""
    header = (row.get("raw_837") or {}).get("claim_header", {})
    statuses = []
    for code in split_rarcs(row.get("rarcs")):
        entry = get_rarc(code)
        if entry is None:
            statuses.append(RarcFieldStatus(code, False, None, None))
        else:
            value = header.get(entry.claim_field)
            statuses.append(RarcFieldStatus(code, True, entry.claim_field, not (value and str(value).strip())))
    return MissingInfoFacts(rarcs=tuple(statuses))


def decide(facts: MissingInfoFacts) -> VerdictResult:
    def result(verdict: Verdict, reason: str, *actions: str) -> VerdictResult:
        return VerdictResult(DenialCategory.MISSING_INFORMATION, verdict, reason, actions)

    if not facts.rarcs:
        return result(Verdict.NEEDS_HUMAN_REVIEW, "no remark code (RARC) says which information is missing",
                      "Call the payer or check the remittance detail to find the missing item.")
    empty = [s for s in facts.rarcs if s.known and s.field_empty]
    if empty:
        fields = ", ".join(f"{s.claim_field} (RARC {s.rarc})" for s in empty)
        return result(Verdict.VALID_DENIAL, f"{fields} is empty on the claim",
                      "Fill in the missing field and submit a corrected claim.")
    unknown = [s.rarc for s in facts.rarcs if not s.known]
    if unknown:
        return result(Verdict.NEEDS_HUMAN_REVIEW,
                      f"remark code {', '.join(unknown)} is not in the RARC table; cannot tell which field it means")
    fields = ", ".join(f"{s.claim_field} (RARC {s.rarc})" for s in facts.rarcs)
    return result(Verdict.PROBABLE_PAYER_ERROR, f"{fields} is populated on the claim",
                  "Appeal: the information the payer says is missing is on the claim.")
