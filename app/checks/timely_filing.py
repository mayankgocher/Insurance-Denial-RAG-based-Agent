"""
Timely filing check (CARC 29).

Facts: days from service to the payer receiving the claim, and whether the
claim carries a delay reason code.

Verdict, in this order (CLAUDE.md §8):
  1. filing limit not stated in the retrieved text -> needs_human_review
     (Aetna and UHC documents do not state one; we never fill in a remembered value)
  2. delay reason code present -> needs_human_review (an exception may apply)
  3. days to file > limit -> valid_denial
  4. otherwise -> probable_payer_error
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from app.checks.types import ExtractedRules, TimelyFilingFacts, VerdictResult
from app.core.enums import DenialCategory, Verdict

# Shown on every timely-filing result: coordination of benefits is out of scope (CLAUDE.md §13).
SECONDARY_PAYER_CAVEAT = ("If this claim is secondary, the filing clock may start from the primary payer's "
                          "response date rather than the service date. Verify before writing off.")


def gather(row: Mapping[str, Any]) -> TimelyFilingFacts:
    service, received = row.get("service_from"), row.get("received_date")
    days = (received - service).days if service and received else None
    return TimelyFilingFacts(service_from=service, received_date=received, days_to_file=days,
                             delay_reason=row.get("delay_reason") or None)


def decide(facts: TimelyFilingFacts, rules: Optional[ExtractedRules]) -> VerdictResult:
    def result(verdict: Verdict, reason: str, *actions: str) -> VerdictResult:
        return VerdictResult(DenialCategory.TIMELY_FILING, verdict, reason, actions, (SECONDARY_PAYER_CAVEAT,))

    filed = f"filed {facts.days_to_file} days after service" if facts.days_to_file is not None else None
    limit = rules.filing_limit_days if rules else None
    source = f" ({rules.source})" if rules and rules.source else ""

    if facts.days_to_file is None:
        return result(Verdict.NEEDS_HUMAN_REVIEW, "service date or received date missing; days to file unknown")
    if limit is None:
        return result(Verdict.NEEDS_HUMAN_REVIEW,
                      f"{filed}; the payer's documents do not state a filing limit",
                      "Check the filing limit in the provider's participation agreement.")
    if facts.delay_reason:
        return result(Verdict.NEEDS_HUMAN_REVIEW,
                      f"{filed}; limit {limit} days{source}; delay reason code {facts.delay_reason} "
                      f"on the claim, so an exception may apply",
                      "Gather proof of the cause of the delay and request an exception or appeal.")
    if facts.days_to_file > limit:
        return result(Verdict.VALID_DENIAL, f"{filed}; limit {limit} days{source}",
                      "Write off unless there is proof of timely filing (e.g. a clearinghouse acceptance report).")
    return result(Verdict.PROBABLE_PAYER_ERROR, f"{filed}, within the {limit}-day limit{source}",
                  "Appeal with proof of the received date.")
