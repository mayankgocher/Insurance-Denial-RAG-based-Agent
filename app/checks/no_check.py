"""
Categories without a deterministic check -> always needs_human_review.

Coding, non-covered, eligibility, contractual and other denials depend on
information we do not have (member benefit documents, coding review,
contracts), so the honest answer is to send them to a person with a
pointer to what to check. Plan-level coverage (CARC 96/204) is
deliberately out of scope (CLAUDE.md §13).
"""

from __future__ import annotations

from app.checks.types import NoCheckFacts, VerdictResult
from app.core.enums import DenialCategory, Verdict

_GUIDANCE = {
    DenialCategory.NON_COVERED: ("plan-level benefit coverage cannot be checked: member plan documents are not "
                                 "public and the claim does not identify the plan",
                                 "Check the member's benefit document or run an eligibility inquiry."),
    DenialCategory.PATIENT_ELIGIBILITY: ("member eligibility cannot be checked from the claim history",
                                         "Run an eligibility inquiry and bill the correct payer."),
    DenialCategory.CODING_ERROR: ("coding denials need a coder to review the code and modifier combination",
                                  "Have a coder review the procedure code and modifiers, then correct or appeal."),
    DenialCategory.CONTRACTUAL: ("contractual adjustments depend on the provider's contract, which is not available",
                                 "Compare the payment with the contracted fee schedule."),
    DenialCategory.OTHER: ("no deterministic check exists for this denial code",
                           "Review the remittance and the payer's documents manually."),
}


def gather(category: DenialCategory, carc: str | None) -> NoCheckFacts:
    return NoCheckFacts(category=category, carc=carc)


def decide(facts: NoCheckFacts) -> VerdictResult:
    reason, action = _GUIDANCE.get(facts.category, _GUIDANCE[DenialCategory.OTHER])
    return VerdictResult(facts.category, Verdict.NEEDS_HUMAN_REVIEW, reason, (action,))
