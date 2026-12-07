"""
Medical necessity check (CARC 50).

Facts: the patient's conservative-care history before the procedure
(CLAUDE.md §8, identical to the generator's definition):

    visits            = same subscriber, diagnosis in the procedure's family,
                        CPT in the conservative-care set, date before the procedure
    conservative_weeks = (procedure date − earliest visit).days // 7    (0 if no visits)
    formal_pt_weeks    = number of distinct ISO weeks with a 97110 or 97140 visit

Verdict, in this order:
  1. the CPT has no procedure family          -> needs_human_review (no coverage policy exists)
  2. no history rows for the patient          -> needs_human_review
  3. no coverage-policy chunk passed the reranker threshold -> needs_human_review
  4. minimum weeks not stated                 -> needs_human_review
  5. formal-PT rule not established (`pt_rule_known` False) -> needs_human_review
  6. criteria met -> probable_payer_error, else valid_denial

Interpretation of a null `min_formal_pt_weeks` (recorded in PROGRESS.md):
the minimum duration (`min_weeks`) is the threshold that must be stated. A
formal-PT minimum is a second, optional requirement: Cigna's knee/hip
policies and both lumbar MRI policies ask for a duration of conservative
care without a separate formal-PT minimum. So a null `min_formal_pt_weeks`
means "no formal-PT requirement" and is not checked; a null `min_weeks`
means the criteria are unknown and the check abstains.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping, Optional, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.checks.types import ExtractedRules, MedicalNecessityFacts, VerdictResult
from app.core.enums import DenialCategory, Verdict
from app.core.procedures import FORMAL_PT_CPTS, family_for_cpt
from app.db import queries


def history_weeks(visit_dates_and_cpts: Sequence[tuple], procedure_date: date) -> tuple:
    """
    (conservative_weeks, formal_pt_weeks, first_visit) from (service_date, cpt) pairs.

    Pure, so the arithmetic is unit-tested on its own.
    """
    if not visit_dates_and_cpts:
        return 0, 0, None
    first = min(d for d, _ in visit_dates_and_cpts)
    weeks = (procedure_date - first).days // 7
    pt_weeks = len({d.isocalendar()[:2] for d, cpt in visit_dates_and_cpts if cpt in FORMAL_PT_CPTS})
    return weeks, pt_weeks, first


async def gather(session: AsyncSession, row: Mapping[str, Any]) -> MedicalNecessityFacts:
    cpt = row.get("cpt")
    family = family_for_cpt(cpt) if cpt else None
    proc_date = row.get("service_from")
    visits = []
    if family and row.get("subscriber_id") and proc_date:
        visits = await queries.get_conservative_history(session, row["subscriber_id"], family, proc_date)
    weeks, pt_weeks, first = history_weeks([(v.service_from, v.cpt) for v in visits], proc_date) \
        if visits else (0, 0, None)
    return MedicalNecessityFacts(
        cpt=cpt, procedure_family=family.value if family else None, procedure_date=proc_date,
        visit_count=len(visits), first_visit=first, conservative_weeks=weeks, formal_pt_weeks=pt_weeks,
        visit_claim_ids=tuple(v.claim_id for v in visits),
    )


def _requirement_text(min_weeks: int, min_pt: Optional[int]) -> str:
    text = f"policy requires at least {min_weeks} weeks of conservative care"
    if min_pt:
        text += f", including at least {min_pt} weeks of formal physical therapy"
    return text


def decide(facts: MedicalNecessityFacts, rules: Optional[ExtractedRules]) -> VerdictResult:
    def result(verdict: Verdict, reason: str, *actions: str) -> VerdictResult:
        return VerdictResult(DenialCategory.MEDICAL_NECESSITY, verdict, reason, actions)

    review = Verdict.NEEDS_HUMAN_REVIEW
    if facts.procedure_family is None:
        return result(review, f"no coverage policy in the corpus covers CPT {facts.cpt}",
                      "Review the medical records against the payer's criteria manually.")
    if facts.visit_count == 0:
        return result(review, "no conservative-care history on file for this patient",
                      "Collect the patient's treatment records from before the procedure.")
    history = f"{facts.conservative_weeks} weeks of conservative care, {facts.formal_pt_weeks} weeks of formal PT"
    if rules is None or not rules.coverage_found:
        return result(review, f"{history}; no coverage-policy text found in the payer's documents",
                      "Obtain the payer's clinical criteria for this procedure.")
    if rules.min_weeks is None:
        return result(review, f"{history}; the coverage policy text does not state a minimum duration "
                              "of conservative care",
                      "Obtain the payer's clinical criteria for this procedure.")
    if not rules.pt_rule_known:
        return result(review, f"{history}; the policy text states at least {rules.min_weeks} weeks of conservative "
                              "care, but its formal physical therapy requirement could not be confirmed",
                      "Check the policy's physical therapy requirement before deciding.")

    source = f" ({rules.source})" if rules.source else ""
    weeks_ok = facts.conservative_weeks >= rules.min_weeks
    pt_ok = rules.min_formal_pt_weeks is None or facts.formal_pt_weeks >= rules.min_formal_pt_weeks
    requirement = _requirement_text(rules.min_weeks, rules.min_formal_pt_weeks) + source
    if weeks_ok and pt_ok:
        return result(Verdict.PROBABLE_PAYER_ERROR, f"{history}; {requirement}",
                      "Appeal with the treatment history and the policy criteria.")
    return result(Verdict.VALID_DENIAL, f"{history}; {requirement}",
                  "Do not appeal on the current records; resubmit only if more conservative care is documented.")
