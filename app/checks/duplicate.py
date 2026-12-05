"""
Duplicate check (CARC 18).

Facts: is there an earlier claim with the same subscriber + CPT + service
date + rendering NPI, received before this one? And the claim frequency
code (1 original, 7 replacement, 8 void).

Verdict, in this order (CLAUDE.md §8):
  a match key is missing        -> needs_human_review (we cannot search reliably)
  frequency 7 (replacement)     -> probable_payer_error (a replacement is meant to repeat the original)
  frequency 1 and match found   -> valid_denial
  frequency 1 and no match      -> probable_payer_error (flagged as duplicate of nothing)
  any other frequency (e.g. 8)  -> needs_human_review
"""

from __future__ import annotations

from typing import Any, Mapping

from sqlalchemy.ext.asyncio import AsyncSession

from app.checks.types import DuplicateFacts, VerdictResult
from app.core.enums import DenialCategory, Verdict
from app.db import queries

MATCH_KEYS = ("subscriber_id", "cpt", "service_from", "rendering_npi", "received_date")


async def gather(session: AsyncSession, row: Mapping[str, Any]) -> DuplicateFacts:
    missing = tuple(k for k in MATCH_KEYS if not row.get(k))
    prior = None
    if not missing:
        prior = await queries.find_prior_duplicate(
            session, subscriber_id=row["subscriber_id"], cpt=row["cpt"], service_from=row["service_from"],
            rendering_npi=row["rendering_npi"], received_before=row["received_date"],
            exclude_claim_id=row.get("claim_id"))
    return DuplicateFacts(frequency=row.get("frequency") or None, missing_keys=missing,
                          prior_claim_id=prior.claim_id if prior else None,
                          prior_received=prior.received_date if prior else None)


def decide(facts: DuplicateFacts) -> VerdictResult:
    def result(verdict: Verdict, reason: str, *actions: str) -> VerdictResult:
        return VerdictResult(DenialCategory.DUPLICATE, verdict, reason, actions)

    if facts.missing_keys:
        return result(Verdict.NEEDS_HUMAN_REVIEW,
                      f"cannot search for an earlier claim: {', '.join(facts.missing_keys)} missing")
    if facts.frequency == "7":
        return result(Verdict.PROBABLE_PAYER_ERROR,
                      "claim is a replacement (frequency 7), which is meant to repeat the original",
                      "Appeal: the payer should process the replacement claim.")
    if facts.frequency in (None, "1"):
        if facts.prior_claim_id:
            return result(Verdict.VALID_DENIAL,
                          f"earlier claim {facts.prior_claim_id} (received {facts.prior_received}) has the same "
                          "member, procedure, service date and rendering provider",
                          f"Do not resubmit; check the status of claim {facts.prior_claim_id} instead.")
        return result(Verdict.PROBABLE_PAYER_ERROR,
                      "no earlier claim with the same member, procedure, service date and rendering provider",
                      "Appeal: there is no original claim for this to duplicate.")
    return result(Verdict.NEEDS_HUMAN_REVIEW, f"claim frequency code {facts.frequency} is not handled by this check")
