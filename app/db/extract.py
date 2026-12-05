"""
Flatten a raw 835 + 837 pair into the column values of the `claims` table.

Used by seeding, and later by the API when a raw claim is posted, so both
paths produce identical rows. Both documents are validated against the EDI
models first: malformed input fails here, not in a check.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from app.core.carc import normalize_code
from app.core.payers import payer_key
from app.core.rarc import split_rarcs
from app.db.models import Claim
from app.models.edi_835 import EDI835
from app.models.edi_837 import EDI837


def _to_date(value: Optional[str]) -> Optional[date]:
    return date.fromisoformat(value) if value else None


def _blank_to_none(value: Optional[str]) -> Optional[str]:
    """The 837 uses "" for absent fields. Store NULL so 'is it present?' is one test."""
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def main_carc(e835: EDI835) -> Optional[str]:
    """
    The claim's main adjustment reason: the adjustment with the largest amount.

    The generated data has exactly one adjustment per claim (CO-45 for paid
    claims, the denial CARC for denied ones). Real remittances can carry
    several; the largest one is the reason most of the money was withheld.
    Ties keep the first listed.
    """
    if not e835.adjustments:
        return None
    best = max(e835.adjustments, key=lambda a: a.pcla_AdjustmentAmount)
    return normalize_code(best.pcla_AdjustmentReason)


def claim_row(edi_835: Dict[str, Any], edi_837: Dict[str, Any], *, was_paid: Optional[bool] = None,
              outcome: Optional[str] = None, appeal_submitted: bool = False,
              appeal_outcome: Optional[str] = None) -> Dict[str, Any]:
    """Return a dict of `Claim` column values. Raises pydantic.ValidationError on bad input."""
    e835 = EDI835.model_validate(edi_835)
    e837 = EDI837.model_validate(edi_837)
    c, h = e835.claim, e837.claim_header
    line = e837.service_lines[0] if e837.service_lines else None

    rarcs: List[str] = []
    for sl in e835.service_lines:
        for code in split_rarcs(sl.pcl_RemarkCodes):
            if code not in rarcs:
                rarcs.append(code)

    payer_name = h.ec_PayerName or (e835.payment.cp_PayerName if e835.payment else None)
    key = payer_key(payer_name)
    if was_paid is None:
        # Status 4 = denied (EDI 835 CLP02). Used for raw claims without a label.
        was_paid = c.pc_ClaimStatus != "4"

    return {
        "claim_id": c.pc_ClaimID,
        "payer": key.value if key else None,
        "payer_name": payer_name,
        "insurance_type": c.pc_InsuranceType or h.ec_InsuranceType,
        "status": c.pc_ClaimStatus,
        "amount": c.pc_ClaimAmount,
        "paid": c.pc_ClaimPaid,
        "carc": main_carc(e835),
        "rarcs": ",".join(rarcs) or None,
        "service_from": _to_date(h.ec_ServiceDateFrom or c.pc_StatementBegin),
        "service_to": _to_date(h.ec_ServiceDateTo or c.pc_StatementEnd),
        "received_date": _to_date(c.pc_ReceivedDate),
        "cpt": _blank_to_none(line.cd_ProcedureCode) if line else None,
        "cpts": ",".join(sl.cd_ProcedureCode for sl in e837.service_lines if sl.cd_ProcedureCode) or None,
        "modifier": _blank_to_none(line.cd_Modifier1) if line else None,
        "principal_diagnosis": _blank_to_none(h.ec_PrincipalDiagnosis),
        "subscriber_id": _blank_to_none(h.ec_SubscriberID),
        "patient_first": c.pc_PatientFirst,
        "patient_last": c.pc_PatientLast,
        "rendering_npi": _blank_to_none(h.ec_RendProvNPI),
        "billing_npi": _blank_to_none(h.ec_BillProvNPI),
        "prior_auth": _blank_to_none(h.ec_PriorAuthorization),
        "delay_reason": _blank_to_none(h.ec_DelayReasonCode),
        "frequency": _blank_to_none(h.ec_ClaimFrequency),
        "place_of_service": _blank_to_none(h.ec_PlaceOfService),
        "was_paid": was_paid,
        "outcome": outcome,
        "appeal_submitted": appeal_submitted,
        "appeal_outcome": appeal_outcome,
        "raw_835": e835.model_dump(),
        "raw_837": e837.model_dump(),
    }


def orm_to_row(claim: Claim) -> Dict[str, Any]:
    """A stored `Claim` -> the same dict shape `claim_row` returns, so checks take one input type."""
    return {col.name: getattr(claim, col.name) for col in Claim.__table__.columns}


def row_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """A generated record -> row. `ground_truth` is intentionally ignored (never stored)."""
    return claim_row(
        record["edi_835"], record["edi_837"],
        was_paid=record["was_paid"], outcome=record.get("outcome"),
        appeal_submitted=record.get("appeal_submitted", False),
        appeal_outcome=record.get("appeal_outcome"),
    )
