"""
Read queries over the `claims` table used by the checks and the claim builder.

Only data retrieval lives here. Turning a history into "weeks of
conservative care" is the medical-necessity check's job (stage 2).
"""

from __future__ import annotations

from datetime import date
from typing import List, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.claim_builder import PastClaim, PatientContext
from app.core.enums import Payer, ProcedureFamily
from app.core.procedures import CONSERVATIVE_CARE_CPTS, DIAGNOSIS_FAMILIES
from app.db.models import Claim


async def get_claim(session: AsyncSession, claim_id: str) -> Optional[Claim]:
    return await session.get(Claim, claim_id)


async def get_patient_claims(session: AsyncSession, subscriber_id: str) -> List[Claim]:
    """Every claim for one patient, oldest service date first."""
    stmt = (select(Claim)
            .where(Claim.subscriber_id == subscriber_id)
            .order_by(Claim.service_from, Claim.claim_id))
    return list((await session.scalars(stmt)).all())


async def get_conservative_history(session: AsyncSession, subscriber_id: str,
                                   family: ProcedureFamily, before: date) -> List[Claim]:
    """
    Conservative-care visits that count toward a procedure (CLAUDE.md §8):
    same subscriber, principal diagnosis in the procedure's diagnosis family,
    CPT in the conservative-care set, service date strictly before the
    procedure date.

    Denied visits are included on purpose: the visit still happened, the
    denial was about billing, not about whether the patient was treated.
    This matches how the generator defines the history.
    """
    stmt = (select(Claim)
            .where(Claim.subscriber_id == subscriber_id,
                   Claim.principal_diagnosis.in_(sorted(DIAGNOSIS_FAMILIES[ProcedureFamily(family)])),
                   Claim.cpt.in_(sorted(CONSERVATIVE_CARE_CPTS)),
                   Claim.service_from < before)
            .order_by(Claim.service_from, Claim.claim_id))
    return list((await session.scalars(stmt)).all())


async def find_prior_duplicate(session: AsyncSession, *, subscriber_id: str, cpt: str, service_from: date,
                               rendering_npi: str, received_before: date,
                               exclude_claim_id: Optional[str] = None) -> Optional[Claim]:
    """
    The earliest-received claim with the same subscriber, CPT, service date and
    rendering NPI that the payer received strictly before `received_before`.
    The duplicate check's definition (CLAUDE.md §8).
    """
    stmt = (select(Claim)
            .where(Claim.subscriber_id == subscriber_id, Claim.cpt == cpt,
                   Claim.service_from == service_from, Claim.rendering_npi == rendering_npi,
                   Claim.received_date < received_before)
            .order_by(Claim.received_date, Claim.claim_id)
            .limit(1))
    if exclude_claim_id:
        stmt = stmt.where(Claim.claim_id != exclude_claim_id)
    return (await session.scalars(stmt)).first()


async def load_patient_context(session: AsyncSession, subscriber_id: str) -> Optional[PatientContext]:
    """
    Everything the claim builder needs about an existing patient, or None if
    the patient has no stored claims. The payer is taken from their claims
    (each generated patient has exactly one payer).
    """
    claims = await get_patient_claims(session, subscriber_id)
    if not claims:
        return None
    payers = {c.payer for c in claims if c.payer}
    if len(payers) != 1:
        raise ValueError(f"patient {subscriber_id} has claims with {len(payers)} payers: {sorted(payers)}")
    named = next((c for c in claims if c.patient_first), claims[0])
    return PatientContext(
        subscriber_id=subscriber_id,
        payer=Payer(payers.pop()),
        first_name=named.patient_first or "",
        last_name=named.patient_last or "",
        claims=[PastClaim(c.claim_id, c.cpt, c.principal_diagnosis, c.service_from,
                          c.rendering_npi, c.billing_npi, c.amount, c.received_date) for c in claims],
    )


async def find_claims(session: AsyncSession, *, payer: Optional[str] = None, carc: Optional[str] = None,
                      cpt: Optional[str] = None, denied: Optional[bool] = None,
                      limit: int = 100) -> Sequence[Claim]:
    """Filtered claim listing (backs GET /claims)."""
    stmt = select(Claim)
    if payer:
        stmt = stmt.where(Claim.payer == payer)
    if carc:
        stmt = stmt.where(Claim.carc == carc)
    if cpt:
        stmt = stmt.where(Claim.cpt == cpt)
    if denied is not None:
        stmt = stmt.where(Claim.was_paid.is_(not denied))
    stmt = stmt.order_by(Claim.claim_id).limit(limit)
    return (await session.scalars(stmt)).all()
