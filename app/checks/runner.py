"""
Dispatch: run the check for the claim's own category (CLAUDE.md §8).

    facts  = await gather_facts(session, row)     # pipeline step 2
    result = decide(facts, rules)                 # pipeline step 5

`row` is a claim as a dict of `claims` columns: `extract.claim_row(...)` for
a posted or built claim, `extract.orm_to_row(claim)` for a stored one.

Only the check for the claim's category runs. Five categories have checks;
every other category gets `NoCheckFacts` and a needs_human_review verdict.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Union

from sqlalchemy.ext.asyncio import AsyncSession

from app.checks import duplicate, medical_necessity, missing_information, no_check, prior_auth, timely_filing
from app.checks.types import (DuplicateFacts, ExtractedRules, MedicalNecessityFacts, MissingInfoFacts,
                              NoCheckFacts, PriorAuthFacts, TimelyFilingFacts, VerdictResult)
from app.core.carc import category_for
from app.core.enums import DenialCategory

Facts = Union[TimelyFilingFacts, PriorAuthFacts, MedicalNecessityFacts, DuplicateFacts, MissingInfoFacts,
              NoCheckFacts]


async def gather_facts(session: AsyncSession, row: Mapping[str, Any]) -> Facts:
    category = category_for(row.get("carc") or "")
    if category == DenialCategory.TIMELY_FILING:
        return timely_filing.gather(row)
    if category == DenialCategory.PRIOR_AUTH:
        return prior_auth.gather(row)
    if category == DenialCategory.MEDICAL_NECESSITY:
        return await medical_necessity.gather(session, row)
    if category == DenialCategory.DUPLICATE:
        return await duplicate.gather(session, row)
    if category == DenialCategory.MISSING_INFORMATION:
        return missing_information.gather(row)
    return no_check.gather(category, row.get("carc"))


def decide(facts: Facts, rules: Optional[ExtractedRules] = None) -> VerdictResult:
    """`rules` is only read by timely filing and medical necessity; None there means 'nothing extracted'."""
    if isinstance(facts, TimelyFilingFacts):
        return timely_filing.decide(facts, rules)
    if isinstance(facts, PriorAuthFacts):
        return prior_auth.decide(facts)
    if isinstance(facts, MedicalNecessityFacts):
        return medical_necessity.decide(facts, rules)
    if isinstance(facts, DuplicateFacts):
        return duplicate.decide(facts)
    if isinstance(facts, MissingInfoFacts):
        return missing_information.decide(facts)
    return no_check.decide(facts)
