"""
Synthetic claim generator, aligned with the policy corpus.

What it produces
----------------
About 4,500 claims for 400 reusable patients. Patients follow realistic
care journeys, so a claim's history can be looked up:

    knee / hip pain  ->  office visits, physical therapy, injections  ->  joint replacement
    low back pain    ->  office visits, physical therapy              ->  lumbar MRI
    routine care     ->  office visits and labs

Each record has the same shape the API already ingests:
    {"edi_835": ..., "edi_837": ..., "was_paid": ..., "outcome": ...}
plus three new keys:
    "appeal_submitted", "appeal_outcome"   -> the recovery label for statistics
    "ground_truth"                         -> what a correct analysis should conclude
                                              (used later by the evaluation set)

Design rules
------------
1. Outcomes are probabilistic, never fixed rules. A claim that meets the
   criteria is still occasionally denied, and a claim that fails them is
   sometimes paid. This keeps any model trained on this data honest.
2. Treatment histories are spread across a wide range (0 to 26 weeks), so
   whatever threshold a policy states, some patients fall on each side.
3. Every rule the generator uses is tagged with whether it appears in the
   ingested documents (`in_corpus`). When it does not, the correct system
   behaviour is to abstain, and ground_truth says so.

Run it:
    python -m app.data.synthetic_generator --out data/synthetic_claims.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

# ═══════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

AS_OF = date(2026, 11, 1)            # "today" for the dataset; fixed for reproducibility
WINDOW_START = date(2024, 7, 1)      # earliest service date
WINDOW_END = date(2026, 10, 15)      # latest service date
PENDING_DAYS = 60                    # denials newer than this have no outcome yet

# Payers. `filing_limit_days` drives the data; `filing_limit_in_corpus` says
# whether the ingested manuals actually state it.
PAYERS: Dict[str, Dict[str, Any]] = {
    "AETNA": {
        "name": "Aetna", "id": "AETNA-001", "insurance_type": "Commercial",
        "filing_limit_days": 90, "filing_limit_in_corpus": False,   # manual does not state a limit
        "requires_prior_auth": True,
    },
    "CIGNA": {
        "name": "Cigna", "id": "CIGNA-001", "insurance_type": "Commercial",
        "filing_limit_days": 90, "filing_limit_in_corpus": True,    # cigna__manual__filing: 90 days (participating)
        "requires_prior_auth": True,
    },
    "UHC": {
        "name": "UnitedHealthcare", "id": "UHC-001", "insurance_type": "Commercial",
        "filing_limit_days": 90, "filing_limit_in_corpus": False,   # admin guide: "refer to your Participation Agreement"
        "requires_prior_auth": True,
    },
    "MEDICARE": {
        "name": "Medicare Part B", "id": "MEDICARE-B", "insurance_type": "Medicare",
        "filing_limit_days": 365, "filing_limit_in_corpus": True,   # cms ch.1: 12-month timely filing limit
        "requires_prior_auth": False,                               # traditional Medicare: no PA for these services
    },
}

# Procedure families that have coverage policies in the corpus.
PROCEDURE_FAMILIES: Dict[str, Dict[str, Any]] = {
    "knee_replacement": {
        "codes": ["27447", "27447", "27447", "27446"],   # mostly total, some partial
        "diagnoses": ["M17.11", "M17.12", "M17.0"],      # osteoarthritis, right / left / bilateral knee
        "amount": (24000, 42000), "pos": ["22", "21"], "specialty": "Orthopaedic Surgery",
    },
    "hip_replacement": {
        "codes": ["27130", "27130", "27130", "27125", "27132"],
        "diagnoses": ["M16.11", "M16.12", "M16.0"],
        "amount": (25000, 44000), "pos": ["22", "21"], "specialty": "Orthopaedic Surgery",
    },
    "lumbar_mri": {
        "codes": ["72148", "72148", "72149", "72158"],
        "diagnoses": ["M54.50", "M54.59", "M51.16", "M54.16"],
        "amount": (1100, 3200), "pos": ["22", "11"], "specialty": "Diagnostic Radiology",
    },
}

# Medical-necessity rules, per payer and procedure family.
#   min_weeks     : minimum weeks of conservative (non-surgical) care
#   min_pt_weeks  : minimum weeks of *formal* physical therapy within that
#   in_corpus     : does the ingested document state this rule?
# Where in_corpus is False the numbers only drive the synthetic outcomes;
# the system itself has no document to compare against and should abstain.
NECESSITY_RULES: Dict[tuple, Dict[str, Any]] = {
    ("AETNA", "knee_replacement"): {"min_weeks": 12, "min_pt_weeks": 6, "in_corpus": True,
                                    "source": "aetna__coverage__knee (CPB 0660)"},
    ("AETNA", "hip_replacement"):  {"min_weeks": 12, "min_pt_weeks": 6, "in_corpus": True,
                                    "source": "aetna__coverage__hip (CPB 0287)"},
    ("AETNA", "lumbar_mri"):       {"min_weeks": 6, "min_pt_weeks": 0, "in_corpus": True,
                                    "source": "aetna__coverage__spine-mri (CPB 0236)"},
    ("CIGNA", "knee_replacement"): {"min_weeks": 13, "min_pt_weeks": 0, "in_corpus": True,
                                    "source": "cigna__coverage__knee (CMM-311)"},
    ("CIGNA", "hip_replacement"):  {"min_weeks": 13, "min_pt_weeks": 0, "in_corpus": True,
                                    "source": "cigna__coverage__hip (CMM-313)"},
    ("CIGNA", "lumbar_mri"):       {"min_weeks": 6, "min_pt_weeks": 0, "in_corpus": True,
                                    "source": "cigna__coverage__spine-mri"},
    ("UHC", "knee_replacement"):   {"min_weeks": 12, "min_pt_weeks": 0, "in_corpus": False,
                                    "source": "uhc__coverage__knee defers to InterQual"},
    ("UHC", "hip_replacement"):    {"min_weeks": 12, "min_pt_weeks": 0, "in_corpus": False,
                                    "source": "uhc__coverage__hip defers to InterQual"},
    ("UHC", "lumbar_mri"):         {"min_weeks": 6, "min_pt_weeks": 0, "in_corpus": False,
                                    "source": "no UHC spine imaging policy in corpus"},
    ("MEDICARE", "knee_replacement"): {"min_weeks": 12, "min_pt_weeks": 0, "in_corpus": False,
                                       "source": "no Medicare LCD in corpus"},
    ("MEDICARE", "hip_replacement"):  {"min_weeks": 12, "min_pt_weeks": 0, "in_corpus": False,
                                       "source": "no Medicare LCD in corpus"},
    ("MEDICARE", "lumbar_mri"):       {"min_weeks": 6, "min_pt_weeks": 0, "in_corpus": False,
                                       "source": "no Medicare LCD in corpus"},
}

# Conservative-care services. Formal PT is tracked separately because
# Aetna requires at least half the conservative period to be formal PT.
PT_CODES = {"97110": (120, 260), "97140": (110, 220)}     # therapeutic exercise, manual therapy
PT_EVAL = ("97161", (180, 300))                           # PT evaluation
INJECTION = ("20610", (180, 450))                         # major joint injection
OFFICE_VISITS = {"99213": (110, 180), "99214": (160, 260)}
CONSERVATIVE_CODES = set(PT_CODES) | {PT_EVAL[0], INJECTION[0]} | set(OFFICE_VISITS)

ROUTINE_DIAGNOSES = ["E11.9", "I10", "E78.5", "J06.9", "Z00.00"]
ROUTINE_EXTRAS = {"80053": (40, 90), "36415": (10, 20), "83036": (25, 60)}

# Spread of conservative-care durations (weeks). Deliberately wide so that
# any threshold splits the population.
SURGERY_WEEKS = [0, 2, 4, 6, 8, 10, 12, 13, 14, 16, 20, 26]
MRI_WEEKS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12]
PT_FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]

# Recovery probabilities by scenario (chance that an appeal or corrected
# claim gets the denial overturned).
RECOVERY_P = {
    "auth_never_obtained": 0.08,
    "auth_obtained_not_transmitted": 0.85,   # resubmit with the auth number
    "auth_on_claim_denied_anyway": 0.88,     # payer error
    "necessity_criteria_not_met": 0.12,
    "necessity_criteria_met": 0.80,          # payer error
    "late_no_delay_reason": 0.04,
    "late_with_delay_reason": 0.55,
    "on_time_denied_anyway": 0.90,           # payer error
    "missing_field": 0.85,                   # corrected claim
    "field_present_denied_anyway": 0.85,     # payer error
    "exact_duplicate": 0.03,
    "replacement_flagged_duplicate": 0.80,   # payer error
    "no_prior_claim_flagged_duplicate": 0.85,  # payer error
    "modifier_inconsistent": 0.65,
    "bundled_service": 0.30,
    "plan_exclusion": 0.10,
    "coverage_terminated": 0.15,
}

FIRST_NAMES = ["Ravi", "Anita", "James", "Maria", "Wei", "Fatima", "John", "Priya", "Carlos", "Emily",
               "Arjun", "Sofia", "David", "Meera", "Liam", "Aisha", "Noah", "Kavya", "Ethan", "Grace"]
LAST_NAMES = ["Sharma", "Smith", "Garcia", "Chen", "Patel", "Johnson", "Khan", "Brown", "Lopez", "Iyer",
              "Miller", "Davis", "Nguyen", "Wilson", "Reddy", "Moore", "Taylor", "Singh", "Clark", "Lee"]


# ═══════════════════════════════════════════════════════════════════════════
# 2. GENERATOR
# ═══════════════════════════════════════════════════════════════════════════

class _Generator:
    def __init__(self, n_patients: int, seed: int):
        self.rng = random.Random(seed)          # local RNG: no global side effects
        self.n_patients = n_patients
        self.claims: List[Dict[str, Any]] = []
        self._claim_seq = 0
        self.providers = self._make_providers()

    # ── helpers ────────────────────────────────────────────────────────────
    def _npi(self) -> str:
        return "1" + "".join(str(self.rng.randint(0, 9)) for _ in range(9))

    def _make_providers(self) -> Dict[str, List[Dict[str, str]]]:
        specialties = {"Orthopaedic Surgery": 4, "Diagnostic Radiology": 3,
                       "Physical Therapist": 4, "Family Medicine": 6}
        return {s: [{"npi": self._npi(), "billing_npi": self._npi(), "specialty": s} for _ in range(k)]
                for s, k in specialties.items()}

    def _amount(self, lo_hi: tuple) -> float:
        return round(self.rng.uniform(*lo_hi), 2)

    def _next_claim_id(self) -> str:
        self._claim_seq += 1
        return f"SYN-26-{self._claim_seq:06d}"

    # ── patients ───────────────────────────────────────────────────────────
    def _make_patient(self, i: int) -> Dict[str, Any]:
        age = self.rng.choice([self.rng.randint(35, 64)] * 3 + [self.rng.randint(65, 85)])
        if age >= 65 and self.rng.random() < 0.85:
            payer = "MEDICARE"
        else:
            payer = self.rng.choice(["AETNA", "CIGNA", "UHC"])
        return {
            "subscriber_id": f"MBR{100000000 + i}",
            "first": self.rng.choice(FIRST_NAMES), "last": self.rng.choice(LAST_NAMES),
            "age": age, "payer": payer,
            "pcp": self.rng.choice(self.providers["Family Medicine"]),
        }

    # ── claim construction ─────────────────────────────────────────────────
    def _build(self, patient: Dict[str, Any], cpt: str, dx: str, dos: date, amount: float,
               provider: Dict[str, str], pos: str, modifier: str = "",
               prior_auth: str = "", frequency: str = "1") -> Dict[str, Any]:
        """Build a claim in its submitted (clean, paid) form. Denials are applied afterwards."""
        payer = PAYERS[patient["payer"]]
        received = dos + timedelta(days=self._normal_lag())
        claim_id = self._next_claim_id()
        paid = round(amount * self.rng.uniform(0.60, 0.95), 2)
        return {
            "was_paid": True,
            "outcome": "paid",
            "appeal_submitted": False,
            "appeal_outcome": None,
            "edi_835": {
                "claim": {
                    "pc_ClaimID": claim_id, "pc_ClaimStatus": "1",
                    "pc_ClaimAmount": amount, "pc_ClaimPaid": paid,
                    "pc_InsuranceType": payer["insurance_type"],
                    "pc_ReceivedDate": received.isoformat(),
                    "pc_StatementBegin": dos.isoformat(), "pc_StatementEnd": dos.isoformat(),
                    "pc_PatientLast": patient["last"], "pc_PatientFirst": patient["first"],
                    "pc_PriorAuthNum": prior_auth or None,
                    "pc_RenderingID": provider["npi"],
                },
                "payment": {
                    "cp_PayerName": payer["name"], "cp_PayerID": payer["id"],
                    "cp_PaymentAmount": paid,
                    "cp_EffectiveDate": (received + timedelta(days=self.rng.randint(7, 30))).isoformat(),
                },
                "service_lines": [{
                    "pcl_ProcedureCode": cpt, "pcl_ProcedureModifier1": modifier or None,
                    "pcl_ChargedAmount": amount, "pcl_PaidAmount": paid,
                    "pcl_ServiceDate": dos.isoformat(), "pcl_RemarkCodes": "",
                }],
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO", "pcla_AdjustmentReason": "45",
                    "pcla_AdjustmentAmount": round(amount - paid, 2),
                }],
            },
            "edi_837": {
                "claim_header": {
                    "ec_ClaimNo": claim_id, "ec_Amount": amount,
                    "ec_PayerName": payer["name"], "ec_PayerID": payer["id"],
                    "ec_InsuranceType": payer["insurance_type"],
                    "ec_PrincipalDiagnosis": dx,
                    "ec_ServiceDateFrom": dos.isoformat(), "ec_ServiceDateTo": dos.isoformat(),
                    "ec_BillProvNPI": provider["billing_npi"], "ec_RendProvNPI": provider["npi"],
                    "ec_RendProvSpecialty": provider["specialty"],
                    "ec_PriorAuthorization": prior_auth,
                    "ec_ClaimFrequency": frequency, "ec_DelayReasonCode": "",
                    "ec_SubscriberID": patient["subscriber_id"],
                    "ec_PatientRelationship": "18",          # self
                    "ec_PlaceOfService": pos,
                },
                "service_lines": [{
                    "cd_ProcedureCode": cpt, "cd_Modifier1": modifier,
                    "cd_Amount": amount, "cd_Quantity": 1, "cd_DiagPointer1": "1",
                    "cd_PlaceOfService": pos, "cd_ServiceDateFrom": dos.isoformat(),
                    "cd_PriorAuthNo": prior_auth,
                }],
            },
            "ground_truth": {
                "patient_payer": patient["payer"], "scenario": "clean",
                "denial_category": None, "expected_verdict": None, "recovery_path": None,
            },
        }

    def _normal_lag(self) -> int:
        """Days from service to payer receipt for a normally filed claim."""
        return max(1, int(self.rng.lognormvariate(2.6, 0.6)))    # median ~13 days

    # ── care journeys ──────────────────────────────────────────────────────
    def _random_date(self, start: date, end: date) -> date:
        return start + timedelta(days=self.rng.randint(0, max(0, (end - start).days)))

    def _journey_procedure(self, patient: Dict[str, Any], family: str) -> None:
        """Conservative care leading up to a knee/hip replacement or a lumbar MRI."""
        fam = PROCEDURE_FAMILIES[family]
        weeks = self.rng.choice(MRI_WEEKS if family == "lumbar_mri" else SURGERY_WEEKS)
        pt_weeks = round(weeks * self.rng.choice(PT_FRACTIONS))
        dx = self.rng.choice(fam["diagnoses"])

        earliest = WINDOW_START + timedelta(weeks=weeks)
        procedure_date = self._random_date(earliest, WINDOW_END)
        start = procedure_date - timedelta(weeks=weeks)
        pcp = patient["pcp"]

        history: List[Dict[str, Any]] = []
        # Office visits: one at the start, then roughly every 4 weeks.
        visit_day = start if weeks > 0 else procedure_date - timedelta(days=self.rng.randint(3, 10))
        while visit_day < procedure_date:
            cpt = self.rng.choice(list(OFFICE_VISITS))
            history.append(self._build(patient, cpt, dx, visit_day, self._amount(OFFICE_VISITS[cpt]), pcp, "11"))
            visit_day += timedelta(weeks=4)

        # Formal physical therapy: evaluation, then one visit per week.
        if pt_weeks > 0:
            pt = self.rng.choice(self.providers["Physical Therapist"])
            pt_start = start + timedelta(days=self.rng.randint(1, 6))
            history.append(self._build(patient, PT_EVAL[0], dx, pt_start, self._amount(PT_EVAL[1]), pt, "11"))
            for w in range(pt_weeks):
                day = pt_start + timedelta(weeks=w, days=self.rng.randint(1, 4))
                if day >= procedure_date:
                    break
                cpt = self.rng.choice(list(PT_CODES))
                history.append(self._build(patient, cpt, dx, day, self._amount(PT_CODES[cpt]), pt, "11"))

        # Joint injection for some surgical candidates.
        if family != "lumbar_mri" and weeks >= 4 and self.rng.random() < 0.45:
            day = start + timedelta(weeks=self.rng.randint(1, max(1, weeks - 1)))
            surgeon = self.rng.choice(self.providers["Orthopaedic Surgery"])
            history.append(self._build(patient, INJECTION[0], dx, day, self._amount(INJECTION[1]), surgeon, "11"))

        # History claims keep their diagnosis even when denied, so the history
        # check can always link them to the procedure.
        for c in history:
            self._apply_general_denials(c, patient, keep_diagnosis=True)
        self.claims.extend(history)

        # The procedure itself.
        provider = self.rng.choice(self.providers[fam["specialty"]])
        claim = self._build(patient, self.rng.choice(fam["codes"]), dx, procedure_date,
                            self._amount(fam["amount"]), provider, self.rng.choice(fam["pos"]))
        # Same definition the history check will use: weeks from the first
        # related conservative-care claim to the procedure date.
        first_visit = min(date.fromisoformat(c["edi_837"]["claim_header"]["ec_ServiceDateFrom"]) for c in history)
        conservative_weeks = (procedure_date - first_visit).days // 7
        # Distinct calendar weeks containing a formal PT visit (same rule the history check will use).
        actual_pt_weeks = len({date.fromisoformat(c["edi_837"]["service_lines"][0]["cd_ServiceDateFrom"]).isocalendar()[:2]
                               for c in history
                               if c["edi_837"]["service_lines"][0]["cd_ProcedureCode"] in PT_CODES})
        claim["ground_truth"].update({
            "procedure_family": family,
            "conservative_weeks": conservative_weeks,
            "formal_pt_weeks": actual_pt_weeks,
        })
        self._apply_procedure_denials(claim, patient, family, conservative_weeks, actual_pt_weeks)
        self.claims.append(claim)

    def _journey_routine(self, patient: Dict[str, Any]) -> None:
        """Routine office visits and labs for chronic conditions."""
        dx = self.rng.choice(ROUTINE_DIAGNOSES)
        for _ in range(self.rng.randint(1, 4)):
            day = self._random_date(WINDOW_START, WINDOW_END)
            cpt = self.rng.choice(list(OFFICE_VISITS))
            visit = self._build(patient, cpt, dx, day, self._amount(OFFICE_VISITS[cpt]), patient["pcp"], "11")
            self._apply_general_denials(visit, patient)
            self.claims.append(visit)
            if self.rng.random() < 0.5:
                lab = self.rng.choice(list(ROUTINE_EXTRAS))
                c = self._build(patient, lab, dx, day, self._amount(ROUTINE_EXTRAS[lab]), patient["pcp"], "11")
                self._apply_general_denials(c, patient)
                self.claims.append(c)

    # ═══════════════════════════════════════════════════════════════════════
    # 3. DENIAL ENGINE
    # ═══════════════════════════════════════════════════════════════════════

    def _deny(self, claim: Dict[str, Any], carc: str, category: str, scenario: str,
              expected_verdict: str, recovery_path: str, rarc: str = "") -> None:
        """Turn a paid claim into a denied one and record the ground truth."""
        e835 = claim["edi_835"]
        amount = e835["claim"]["pc_ClaimAmount"]
        e835["claim"]["pc_ClaimStatus"] = "4"
        e835["claim"]["pc_ClaimPaid"] = 0.0
        e835["payment"]["cp_PaymentAmount"] = 0.0
        e835["service_lines"][0]["pcl_PaidAmount"] = 0.0
        e835["service_lines"][0]["pcl_RemarkCodes"] = rarc
        e835["adjustments"] = [{"pcla_AdjustmentGroup": "CO", "pcla_AdjustmentReason": carc,
                                "pcla_AdjustmentAmount": amount}]
        claim["was_paid"] = False
        claim["ground_truth"].update({
            "scenario": scenario, "denial_category": category,
            "expected_verdict": expected_verdict, "recovery_path": recovery_path,
        })

    def _apply_procedure_denials(self, claim, patient, family, weeks, pt_weeks) -> None:
        """Prior authorization, then medical necessity, then the general checks."""
        payer_key = patient["payer"]
        payer = PAYERS[payer_key]
        rule = NECESSITY_RULES[(payer_key, family)]
        meets = weeks >= rule["min_weeks"] and pt_weeks >= rule["min_pt_weeks"]
        claim["ground_truth"].update({
            "necessity_rule": rule, "meets_necessity_criteria": meets,
        })
        hdr = claim["edi_837"]["claim_header"]

        # ── Prior authorization (commercial payers only) ──
        if payer["requires_prior_auth"]:
            auth_obtained = self.rng.random() < (0.88 if meets else 0.50)
            transmitted = auth_obtained and self.rng.random() < 0.85
            auth = f"AUTH{self.rng.randint(10000000, 99999999)}" if auth_obtained else ""
            claim["ground_truth"]["auth_obtained"] = auth_obtained
            if transmitted:
                hdr["ec_PriorAuthorization"] = auth
                claim["edi_837"]["service_lines"][0]["cd_PriorAuthNo"] = auth
                claim["edi_835"]["claim"]["pc_PriorAuthNum"] = auth
                if self.rng.random() < 0.06:
                    return self._deny(claim, "197", "prior_auth", "auth_on_claim_denied_anyway",
                                      "probable_payer_error", "appeal")
            elif auth_obtained:
                if self.rng.random() < 0.90:
                    return self._deny(claim, "197", "prior_auth", "auth_obtained_not_transmitted",
                                      "valid_denial", "corrected_claim")
            else:
                if self.rng.random() < 0.92:
                    return self._deny(claim, "197", "prior_auth", "auth_never_obtained",
                                      "valid_denial", "appeal")

        # ── Medical necessity (post-service review) ──
        if payer["requires_prior_auth"]:
            p_deny = 0.45 if not meets else 0.06     # the payer already reviewed it at authorization
        else:
            p_deny = 0.60 if not meets else 0.08     # Medicare: no prior review
        if self.rng.random() < p_deny:
            if not rule["in_corpus"]:
                verdict = "needs_human_review"
            else:
                verdict = "valid_denial" if not meets else "probable_payer_error"
            scenario = "necessity_criteria_not_met" if not meets else "necessity_criteria_met"
            return self._deny(claim, "50", "medical_necessity", scenario, verdict, "appeal")

        self._apply_general_denials(claim, patient)

    def _apply_general_denials(self, claim: Dict[str, Any], patient: Dict[str, Any],
                               keep_diagnosis: bool = False) -> None:
        """Denials that can hit any claim: timely filing, missing info, coding, coverage."""
        payer = PAYERS[patient["payer"]]
        hdr = claim["edi_837"]["claim_header"]
        dos = date.fromisoformat(hdr["ec_ServiceDateFrom"])
        limit = payer["filing_limit_days"]
        r = self.rng.random()

        # ── Timely filing ──
        if r < 0.035:
            lag = limit + self.rng.randint(5, 200)
            self._set_received(claim, dos + timedelta(days=lag))
            claim["ground_truth"]["days_to_file"] = lag
            if self.rng.random() < 0.95:
                has_reason = self.rng.random() < 0.25
                if has_reason:
                    hdr["ec_DelayReasonCode"] = self.rng.choice(["1", "3", "7", "11"])
                if not payer["filing_limit_in_corpus"] or has_reason:
                    verdict = "needs_human_review"
                else:
                    verdict = "valid_denial"
                scenario = "late_with_delay_reason" if has_reason else "late_no_delay_reason"
                self._deny(claim, "29", "timely_filing", scenario, verdict, "appeal")
            return
        if r < 0.055:
            # Filed close to the deadline but inside it: mostly paid, occasionally denied in error.
            lag = max(1, limit - self.rng.randint(1, 10))
            self._set_received(claim, dos + timedelta(days=lag))
            claim["ground_truth"]["days_to_file"] = lag
            if self.rng.random() < 0.15:
                verdict = "probable_payer_error" if payer["filing_limit_in_corpus"] else "needs_human_review"
                self._deny(claim, "29", "timely_filing", "on_time_denied_anyway", verdict, "appeal")
            return

        # ── Missing information (RARC says which field) ──
        if r < 0.080:
            options = [("ec_RendProvNPI", "N290")]
            if not keep_diagnosis:
                options.append(("ec_PrincipalDiagnosis", "M76"))
            field, rarc = self.rng.choice(options)
            hdr[field] = ""
            self._deny(claim, "16", "missing_information", "missing_field",
                       "valid_denial", "corrected_claim", rarc=rarc)
            return
        if r < 0.084:
            rarc = self.rng.choice(["N290", "M76"])        # field is actually populated
            self._deny(claim, "16", "missing_information", "field_present_denied_anyway",
                       "probable_payer_error", "appeal", rarc=rarc)
            return

        # ── Coding (each band only applies to the matching service type) ──
        cpt = claim["edi_837"]["service_lines"][0]["cd_ProcedureCode"]
        if r < 0.098:
            if cpt in OFFICE_VISITS:
                bad_mod = self.rng.choice(["LT", "RT", "TC"])
                claim["edi_837"]["service_lines"][0]["cd_Modifier1"] = bad_mod
                claim["edi_835"]["service_lines"][0]["pcl_ProcedureModifier1"] = bad_mod
                self._deny(claim, "4", "coding_error", "modifier_inconsistent",
                           "needs_human_review", "corrected_claim")
            return
        if r < 0.108:
            if cpt == "97140":
                self._deny(claim, "97", "coding_error", "bundled_service",
                           "needs_human_review", "appeal")
            return

        # ── Coverage ──
        if r < 0.112:
            carc = "96" if self.rng.random() < 0.5 else "204"
            self._deny(claim, carc, "non_covered", "plan_exclusion", "needs_human_review", "appeal")
            return
        if r < 0.118:
            self._deny(claim, "27", "patient_eligibility", "coverage_terminated",
                       "needs_human_review", "appeal")
            return

    def _set_received(self, claim: Dict[str, Any], received: date) -> None:
        claim["edi_835"]["claim"]["pc_ReceivedDate"] = received.isoformat()
        claim["edi_835"]["payment"]["cp_EffectiveDate"] = (
            received + timedelta(days=self.rng.randint(7, 30))).isoformat()

    # ── duplicates (need an existing claim to copy) ────────────────────────
    def _add_duplicates(self) -> None:
        paid = [c for c in self.claims if c["was_paid"]]
        for original in self.rng.sample(paid, k=int(len(paid) * 0.02)):
            self._duplicate_of(original, frequency="1", scenario="exact_duplicate",
                               verdict="valid_denial")
        for original in self.rng.sample(paid, k=int(len(paid) * 0.006)):
            self._duplicate_of(original, frequency="7", scenario="replacement_flagged_duplicate",
                               verdict="probable_payer_error")
        # Flagged as duplicate with no earlier matching claim at all.
        for c in self.rng.sample(paid, k=int(len(paid) * 0.004)):
            self._deny(c, "18", "duplicate", "no_prior_claim_flagged_duplicate",
                       "probable_payer_error", "appeal")

    def _duplicate_of(self, original: Dict[str, Any], frequency: str, scenario: str, verdict: str) -> None:
        copy = json.loads(json.dumps(original))
        new_id = self._next_claim_id()
        copy["edi_835"]["claim"]["pc_ClaimID"] = new_id
        copy["edi_837"]["claim_header"]["ec_ClaimNo"] = new_id
        copy["edi_837"]["claim_header"]["ec_ClaimFrequency"] = frequency
        received = date.fromisoformat(original["edi_835"]["claim"]["pc_ReceivedDate"])
        self._set_received(copy, received + timedelta(days=self.rng.randint(20, 60)))
        copy["ground_truth"] = {**original["ground_truth"], "duplicate_of": original["edi_835"]["claim"]["pc_ClaimID"]}
        self._deny(copy, "18", "duplicate", scenario, verdict,
                   "none" if scenario == "exact_duplicate" else "appeal")
        self.claims.append(copy)

    # ═══════════════════════════════════════════════════════════════════════
    # 4. OUTCOMES
    # ═══════════════════════════════════════════════════════════════════════

    def _assign_outcomes(self) -> None:
        """Decide what eventually happened to each denied claim."""
        for c in self.claims:
            if c["was_paid"]:
                continue
            remit = date.fromisoformat(c["edi_835"]["payment"]["cp_EffectiveDate"])
            if (AS_OF - remit).days < PENDING_DAYS:
                c["outcome"] = "pending"
                continue
            scenario = c["ground_truth"]["scenario"]
            if self.rng.random() > 0.85:             # some denials are never worked
                c["outcome"] = "written_off"
                continue
            c["appeal_submitted"] = True
            if self.rng.random() < RECOVERY_P[scenario]:
                c["appeal_outcome"] = "overturned"
                c["outcome"] = "recovered"
            else:
                c["appeal_outcome"] = "upheld"
                c["outcome"] = "written_off"

    # ── driver ─────────────────────────────────────────────────────────────
    def run(self) -> List[Dict[str, Any]]:
        for i in range(self.n_patients):
            patient = self._make_patient(i)
            families = []
            if self.rng.random() < 0.85:              # most patients have a procedure journey
                families.append(self.rng.choices(
                    list(PROCEDURE_FAMILIES), weights=[0.38, 0.27, 0.35])[0])
                if self.rng.random() < 0.30:          # some have a second, different one
                    families.append(self.rng.choice([f for f in PROCEDURE_FAMILIES if f != families[0]]))
            for family in families:
                self._journey_procedure(patient, family)
            self._journey_routine(patient)            # everyone has some routine care
        self._add_duplicates()
        self._assign_outcomes()
        self.claims.sort(key=lambda c: c["edi_835"]["claim"]["pc_ReceivedDate"])
        return self.claims


# ═══════════════════════════════════════════════════════════════════════════
# 5. PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════

def generate_dataset(n_patients: int = 400, seed: int = 42) -> List[Dict[str, Any]]:
    """Full dataset: roughly 10 claims per patient."""
    return _Generator(n_patients, seed).run()


def generate_synthetic_claims(n: int = 40, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Backwards-compatible: return exactly n claims for the /claims/seed endpoint
    and tests. Small samples are stratified (about 35% denied) so they always
    contain a usable mix; use generate_dataset() for the realistic full set.
    """
    data = generate_dataset(n_patients=max(60, n // 4), seed=seed)
    rng = random.Random(seed)
    denied = [c for c in data if not c["was_paid"]]
    paid = [c for c in data if c["was_paid"]]
    k_denied = min(len(denied), round(n * 0.35))
    sample = rng.sample(denied, k_denied) + rng.sample(paid, min(len(paid), n - k_denied))
    rng.shuffle(sample)
    return sample


def summarize(claims: List[Dict[str, Any]]) -> Dict[str, Any]:
    denied = [c for c in claims if not c["was_paid"]]
    gt = [c["ground_truth"] for c in denied]
    return {
        "claims": len(claims),
        "patients": len({c["edi_837"]["claim_header"]["ec_SubscriberID"] for c in claims}),
        "denied": len(denied),
        "denial_rate": round(len(denied) / len(claims), 3),
        "by_payer": dict(Counter(c["edi_835"]["payment"]["cp_PayerName"] for c in claims)),
        "denials_by_carc": dict(Counter(c["edi_835"]["adjustments"][0]["pcla_AdjustmentReason"] for c in denied)),
        "denials_by_scenario": dict(Counter(g["scenario"] for g in gt)),
        "expected_verdicts": dict(Counter(g["expected_verdict"] for g in gt)),
        "outcomes": dict(Counter(c["outcome"] for c in claims)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate synthetic claims aligned with the policy corpus.")
    ap.add_argument("--patients", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/synthetic_claims.json")
    args = ap.parse_args()

    dataset = generate_dataset(args.patients, args.seed)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dataset, f, indent=1)
    print(json.dumps(summarize(dataset), indent=2))
    print(f"\nWrote {len(dataset)} claims to {args.out}")
