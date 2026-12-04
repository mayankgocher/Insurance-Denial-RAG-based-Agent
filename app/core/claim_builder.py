"""
Claim builder for `POST /analysis/build` (CLAUDE.md §12).

The UI lets a user describe a denial with a few dropdowns (patient, payer,
procedure code, denial code, plus a few extras). This module turns that
description into a complete, schema-valid 835 + 837 pair, so the analysis
pipeline treats a built claim exactly like a real one.

It is a pure function: the patient's existing claims are passed in
(`PatientContext`, loaded by `app/db/queries.load_patient_context`), so the
builder can be tested without a database and always gives the same claim
for the same input.

Every default is explained below. Defaults matter because they decide what
the checks see, e.g. the service date decides which history counts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.core.carc import normalize_code
from app.core.enums import Payer, ProcedureFamily
from app.core.payers import PAYER_KEY_TO_NAME, payer_key
from app.core.procedures import CONSERVATIVE_CARE_CPTS, DIAGNOSIS_FAMILIES, family_for_cpt
from app.core.rarc import get_rarc
from app.models.edi_835 import EDI835
from app.models.edi_837 import EDI837

NEW_PATIENT = "new"
NEW_PATIENT_SUBSCRIBER_ID = "MBR-NEW-PATIENT"   # matches no stored claim, so a new patient has no history

# The generated data covers services up to 2026-10-15 and treats 2026-11-01
# as "today". A fixed default (not date.today()) keeps builds reproducible.
DEFAULT_SERVICE_DATE = date(2026, 10, 1)
DEFAULT_FILING_LAG_DAYS = 14                    # roughly the median lag in the generated data

# Same payer ids / insurance types the generator writes, so built claims look like stored ones.
PAYER_IDS = {Payer.AETNA: "AETNA-001", Payer.CIGNA: "CIGNA-001", Payer.UHC: "UHC-001", Payer.MEDICARE: "MEDICARE-B"}
INSURANCE_TYPE = {Payer.AETNA: "Commercial", Payer.CIGNA: "Commercial", Payer.UHC: "Commercial",
                  Payer.MEDICARE: "Medicare"}

DEFAULT_DIAGNOSIS = {
    ProcedureFamily.KNEE_REPLACEMENT: "M17.11",
    ProcedureFamily.HIP_REPLACEMENT: "M16.11",
    ProcedureFamily.LUMBAR_MRI: "M54.50",
}
ROUTINE_DIAGNOSIS = "Z00.00"                    # general exam; used when nothing better is known

# Display-only charge when the patient has no earlier claim for the code.
# Roughly the middle of the generator's ranges; never used in a verdict.
TYPICAL_CHARGE = {
    ProcedureFamily.KNEE_REPLACEMENT: 33000.0,
    ProcedureFamily.HIP_REPLACEMENT: 34500.0,
    ProcedureFamily.LUMBAR_MRI: 2150.0,
}
TYPICAL_OTHER_CHARGE = 150.0
BUILT_RENDERING_NPI = "1999999999"              # synthetic placeholder provider for built claims
BUILT_BILLING_NPI = "1999999998"


class BuildSpec(BaseModel):
    """What the user picked in the 'Build a claim' tab. Only the first four are required."""

    patient_id: str = Field(description="subscriber id (MBR...) or 'new'")
    payer: str = Field(description="payer name or key, e.g. 'Cigna' or 'CIGNA'")
    cpt: str
    carc: str

    # Extras, all optional with defaults (see module docstring)
    service_date: Optional[date] = None
    received_date: Optional[date] = None
    delay_reason: Optional[str] = None                 # CARC 29
    auth_on_claim: Optional[bool] = None               # CARC 197; None -> default rule in _prior_auth
    prior_auth_number: Optional[str] = None
    rarc: Optional[str] = None                         # CARC 16
    blank_rarc_field: bool = True                      # CARC 16: is the field the RARC names actually empty?
    frequency: Literal["1", "7", "8"] = "1"            # CARC 18: 7 = replacement claim
    diagnosis: Optional[str] = None
    amount: Optional[float] = None
    rendering_npi: Optional[str] = None


@dataclass(frozen=True)
class PastClaim:
    """The few fields of a stored claim the builder needs."""

    claim_id: str
    cpt: Optional[str]
    diagnosis: Optional[str]
    service_from: Optional[date]
    rendering_npi: Optional[str]
    billing_npi: Optional[str]
    amount: float
    received_date: Optional[date] = None


@dataclass(frozen=True)
class PatientContext:
    subscriber_id: str
    payer: Payer
    first_name: str
    last_name: str
    claims: List[PastClaim] = field(default_factory=list)


@dataclass(frozen=True)
class BuiltClaim:
    edi_835: Dict[str, Any]
    edi_837: Dict[str, Any]
    notes: List[str]          # which defaults were applied, shown to the user for transparency


def build_claim(spec: BuildSpec, patient: Optional[PatientContext] = None) -> BuiltClaim:
    """
    Build a denied claim from a spec.

    `patient` must be given for an existing patient and None for 'new'.
    Raises ValueError for an unknown payer, a payer that does not match the
    existing patient's payer, or a missing/unexpected patient context.
    """
    notes: List[str] = []
    is_new = spec.patient_id.strip().lower() == NEW_PATIENT
    if is_new and patient is not None:
        raise ValueError("patient context given for a new patient")
    if not is_new and patient is None:
        raise ValueError(f"no stored claims for patient {spec.patient_id}")

    key = payer_key(spec.payer)
    if key is None or key == Payer.ALL:
        raise ValueError(f"unknown payer {spec.payer!r}; expected one of {sorted(PAYER_IDS)}")
    if patient is not None and key != patient.payer:
        # The UI locks the payer for existing patients; enforce it here too,
        # otherwise their history would be judged against another payer's rule.
        raise ValueError(f"patient {patient.subscriber_id} is insured by {patient.payer.value}, not {key.value}")

    cpt = spec.cpt.strip()
    carc = normalize_code(spec.carc)
    family = family_for_cpt(cpt)
    past = patient.claims if patient else []

    # The patient's own earlier claim for this service, if any: its date,
    # provider and charge are the most realistic defaults.
    anchor = _anchor_claim(past, cpt, family)

    service_date = spec.service_date or _default_service_date(past, family, anchor, notes)
    received = spec.received_date or _default_received_date(service_date, anchor, notes)
    if received < service_date:
        raise ValueError("received date is before the service date")

    diagnosis = spec.diagnosis or _default_diagnosis(past, family, notes)
    amount = spec.amount if spec.amount is not None else (
        anchor.amount if anchor else TYPICAL_CHARGE.get(family, TYPICAL_OTHER_CHARGE))
    rendering_npi = spec.rendering_npi or (anchor.rendering_npi if anchor and anchor.rendering_npi
                                           else BUILT_RENDERING_NPI)
    billing_npi = anchor.billing_npi if anchor and anchor.billing_npi else BUILT_BILLING_NPI
    prior_auth = _prior_auth(spec, key, family, carc, notes)

    # CARC 16: the RARC names a field; by default that field is left empty,
    # which is the situation the denial describes.
    header_blanks: Dict[str, str] = {}
    rarc = (spec.rarc or "").strip().upper()
    if rarc and spec.blank_rarc_field:
        entry = get_rarc(rarc)
        if entry:
            header_blanks[entry.claim_field] = ""
        else:
            notes.append(f"RARC {rarc} is not in the RARC table; no field was blanked")

    claim_id = _claim_id(spec)
    first = patient.first_name if patient else "New"
    last = patient.last_name if patient else "Patient"
    subscriber_id = patient.subscriber_id if patient else NEW_PATIENT_SUBSCRIBER_ID
    payer_name = PAYER_KEY_TO_NAME[key]
    remit_date = received + timedelta(days=14)
    dos = service_date.isoformat()

    edi_835 = {
        "claim": {
            "pc_ClaimID": claim_id, "pc_ClaimStatus": "4",           # 4 = denied
            "pc_ClaimAmount": amount, "pc_ClaimPaid": 0.0,
            "pc_InsuranceType": INSURANCE_TYPE[key],
            "pc_ReceivedDate": received.isoformat(),
            "pc_StatementBegin": dos, "pc_StatementEnd": dos,
            "pc_PatientLast": last, "pc_PatientFirst": first,
            "pc_PriorAuthNum": prior_auth or None,
            "pc_RenderingID": rendering_npi,
        },
        "payment": {
            "cp_PayerName": payer_name, "cp_PayerID": PAYER_IDS[key],
            "cp_PaymentAmount": 0.0, "cp_EffectiveDate": remit_date.isoformat(),
        },
        "service_lines": [{
            "pcl_ProcedureCode": cpt, "pcl_ChargedAmount": amount, "pcl_PaidAmount": 0.0,
            "pcl_ServiceDate": dos, "pcl_RemarkCodes": rarc,
        }],
        "adjustments": [{"pcla_AdjustmentGroup": "CO", "pcla_AdjustmentReason": carc,
                         "pcla_AdjustmentAmount": amount}],
    }
    header = {
        "ec_ClaimNo": claim_id, "ec_Amount": amount,
        "ec_PayerName": payer_name, "ec_PayerID": PAYER_IDS[key],
        "ec_InsuranceType": INSURANCE_TYPE[key],
        "ec_PrincipalDiagnosis": diagnosis,
        "ec_ServiceDateFrom": dos, "ec_ServiceDateTo": dos,
        "ec_BillProvNPI": billing_npi, "ec_RendProvNPI": rendering_npi,
        "ec_PriorAuthorization": prior_auth,
        "ec_ClaimFrequency": spec.frequency,
        "ec_DelayReasonCode": (spec.delay_reason or "").strip(),
        "ec_SubscriberID": subscriber_id,
        "ec_PatientRelationship": "18",
        "ec_PlaceOfService": "22" if family else "11",
        **header_blanks,
    }
    edi_837 = {
        "claim_header": header,
        "service_lines": [{
            "cd_ProcedureCode": cpt, "cd_Modifier1": "", "cd_Amount": amount, "cd_Quantity": 1,
            "cd_DiagPointer1": "1", "cd_PlaceOfService": header["ec_PlaceOfService"],
            "cd_ServiceDateFrom": dos, "cd_PriorAuthNo": prior_auth,
        }],
    }
    # Validate against the same EDI models stored claims use.
    EDI835.model_validate(edi_835)
    EDI837.model_validate(edi_837)
    return BuiltClaim(edi_835=edi_835, edi_837=edi_837, notes=notes)


# ── defaults ──────────────────────────────────────────────────────────────

def _anchor_claim(past: List[PastClaim], cpt: str, family: Optional[ProcedureFamily]) -> Optional[PastClaim]:
    """
    Latest earlier claim with the same CPT; else, for a procedure, the latest in the same family.

    Among claims on the same service date the one received last wins. A stored
    duplicate shares its original's service date but is received later, and
    the received-date default below must come after every one of them.
    """
    def latest(c: PastClaim):
        return (c.service_from, c.received_date or date.min, c.claim_id)

    same_cpt = [c for c in past if c.cpt == cpt and c.service_from]
    if same_cpt:
        return max(same_cpt, key=latest)
    if family:
        same_family = [c for c in past if c.cpt and family_for_cpt(c.cpt) == family and c.service_from]
        if same_family:
            return max(same_family, key=latest)
    return None


ANCHOR_RECEIVED_GAP_DAYS = 30   # a built claim on an anchor's date arrives a month after the stored one


def _default_received_date(service_date: date, anchor: Optional[PastClaim], notes: List[str]) -> date:
    """
    Normally service + 14 days. But when the build reuses a stored claim's
    service date, the stored claim may itself have been received on or after
    that day (it is often filed weeks later). A built claim received *before*
    the stored one would make the duplicate check miss the original. So the
    built claim is received at least 30 days after the stored one.
    """
    received = service_date + timedelta(days=DEFAULT_FILING_LAG_DAYS)
    if anchor and anchor.received_date and anchor.service_from == service_date:
        after_anchor = anchor.received_date + timedelta(days=ANCHOR_RECEIVED_GAP_DAYS)
        if after_anchor > received:
            notes.append(f"received date defaulted to {ANCHOR_RECEIVED_GAP_DAYS} days after the existing claim "
                         f"{anchor.claim_id} was received ({anchor.received_date.isoformat()})")
            return after_anchor
    notes.append(f"received date defaulted to {DEFAULT_FILING_LAG_DAYS} days after service")
    return received


def _default_service_date(past: List[PastClaim], family: Optional[ProcedureFamily],
                          anchor: Optional[PastClaim], notes: List[str]) -> date:
    """
    Existing procedure in the patient's record -> its date (so the history
    that preceded it counts). Otherwise, if the patient has conservative care
    for this family, one week after the last visit. Otherwise a fixed date.
    """
    if anchor and family and anchor.service_from:
        notes.append(f"service date taken from the patient's existing claim {anchor.claim_id}")
        return anchor.service_from
    if family:
        visits = [c.service_from for c in past
                  if c.service_from and c.cpt in CONSERVATIVE_CARE_CPTS and c.diagnosis in DIAGNOSIS_FAMILIES[family]]
        if visits:
            notes.append("service date set one week after the patient's last related conservative-care visit")
            return max(visits) + timedelta(days=7)
    notes.append(f"service date defaulted to {DEFAULT_SERVICE_DATE.isoformat()}")
    return DEFAULT_SERVICE_DATE


def _default_diagnosis(past: List[PastClaim], family: Optional[ProcedureFamily], notes: List[str]) -> str:
    """The patient's own most recent diagnosis in the family links the claim to their history."""
    dated = sorted((c for c in past if c.diagnosis and c.service_from), key=lambda c: (c.service_from, c.claim_id))
    if family:
        in_family = [c.diagnosis for c in dated if c.diagnosis in DIAGNOSIS_FAMILIES[family]]
        if in_family:
            return in_family[-1]
        notes.append(f"diagnosis defaulted to {DEFAULT_DIAGNOSIS[family]}")
        return DEFAULT_DIAGNOSIS[family]
    if dated:
        return dated[-1].diagnosis
    notes.append(f"diagnosis defaulted to {ROUTINE_DIAGNOSIS}")
    return ROUTINE_DIAGNOSIS


def _prior_auth(spec: BuildSpec, key: Payer, family: Optional[ProcedureFamily], carc: str,
                notes: List[str]) -> str:
    """
    Explicit number or explicit yes/no wins. Without one: an authorization
    is assumed present for a commercial-payer procedure denied for some
    *other* reason (it would normally have been obtained), and absent
    otherwise, including for a CARC 197 denial.
    """
    if spec.prior_auth_number:
        return spec.prior_auth_number.strip()
    on_claim = spec.auth_on_claim
    if on_claim is None:
        on_claim = bool(family) and key != Payer.MEDICARE and carc != "197"
        notes.append(f"authorization number {'assumed present' if on_claim else 'left empty'} by default")
    if not on_claim:
        return ""
    digits = int(hashlib.sha1(_spec_json(spec).encode()).hexdigest(), 16) % 90_000_000 + 10_000_000
    return f"AUTH{digits}"


def _spec_json(spec: BuildSpec) -> str:
    return json.dumps(spec.model_dump(mode="json"), sort_keys=True)


def _claim_id(spec: BuildSpec) -> str:
    """Deterministic: the same spec always gives the same id. 'BLD-' marks it as built, not stored."""
    return "BLD-" + hashlib.sha1(_spec_json(spec).encode()).hexdigest()[:10].upper()
