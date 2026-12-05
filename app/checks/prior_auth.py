"""
Prior authorization check (CARC 197).

Fact: is an authorization number on the claim (`ec_PriorAuthorization`)?

Verdict (CLAUDE.md §8):
  present -> probable_payer_error (the payer denied for a missing auth that is there)
  absent  -> valid_denial, with the action to look for an authorization on file:
             a common cause is an auth that was obtained but not sent on the claim.
"""

from __future__ import annotations

from typing import Any, Mapping

from app.checks.types import PriorAuthFacts, VerdictResult
from app.core.enums import DenialCategory, Verdict

CHECK_AUTH_ON_FILE = ("Check whether an authorization exists on file; if so, resubmit a corrected claim "
                      "with the number.")


def gather(row: Mapping[str, Any]) -> PriorAuthFacts:
    return PriorAuthFacts(auth_number=row.get("prior_auth") or None)


def decide(facts: PriorAuthFacts) -> VerdictResult:
    if facts.auth_present:
        return VerdictResult(DenialCategory.PRIOR_AUTH, Verdict.PROBABLE_PAYER_ERROR,
                             f"authorization number {facts.auth_number} is on the claim",
                             ("Appeal with the authorization approval attached.",))
    return VerdictResult(DenialCategory.PRIOR_AUTH, Verdict.VALID_DENIAL,
                         "no authorization number on the claim", (CHECK_AUTH_ON_FILE,))
