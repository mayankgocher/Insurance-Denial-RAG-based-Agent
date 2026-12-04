"""Claim builder for /analysis/build."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.core.claim_builder import (BUILT_RENDERING_NPI, DEFAULT_SERVICE_DATE, NEW_PATIENT_SUBSCRIBER_ID,
                                    BuildSpec, PastClaim, PatientContext, build_claim)
from app.core.enums import Payer, ProcedureFamily
from app.db import queries
from app.db.extract import claim_row
from app.db.session import make_engine, make_session_factory


def _hdr(built):
    return built.edi_837["claim_header"]


def _new(**kw):
    return BuildSpec(**{"patient_id": "new", "payer": "Aetna", "cpt": "27447", "carc": "50", **kw})


# ── pure builder ──────────────────────────────────────────────────────────

def test_new_patient_claim_is_schema_valid_and_round_trips():
    built = build_claim(_new())
    row = claim_row(built.edi_835, built.edi_837)        # validates against both EDI models
    assert row["payer"] == "AETNA" and row["carc"] == "50" and row["cpt"] == "27447"
    assert row["was_paid"] is False and row["status"] == "4"
    assert row["subscriber_id"] == NEW_PATIENT_SUBSCRIBER_ID
    assert row["service_from"] == DEFAULT_SERVICE_DATE
    assert row["principal_diagnosis"] == "M17.11"
    assert row["paid"] == 0.0


def test_same_spec_same_claim():
    a, b = build_claim(_new()), build_claim(_new())
    assert a.edi_835 == b.edi_835 and a.edi_837 == b.edi_837
    assert _hdr(a)["ec_ClaimNo"].startswith("BLD-")
    assert _hdr(build_claim(_new(carc="29")))["ec_ClaimNo"] != _hdr(a)["ec_ClaimNo"]


def test_unknown_payer_rejected():
    with pytest.raises(ValueError, match="unknown payer"):
        build_claim(_new(payer="Blue Cross"))


def test_existing_patient_payer_is_locked():
    ctx = PatientContext("MBR1", Payer.CIGNA, "A", "B", [])
    with pytest.raises(ValueError, match="insured by CIGNA"):
        build_claim(BuildSpec(patient_id="MBR1", payer="Aetna", cpt="27447", carc="50"), ctx)


def test_patient_context_required_for_existing_patient():
    with pytest.raises(ValueError):
        build_claim(BuildSpec(patient_id="MBR1", payer="Aetna", cpt="27447", carc="50"))
    with pytest.raises(ValueError):
        build_claim(_new(), PatientContext("MBR1", Payer.AETNA, "A", "B", []))


def test_timely_filing_extras():
    built = build_claim(_new(carc="29", service_date=date(2026, 1, 5), received_date=date(2026, 10, 10),
                             delay_reason="7"))
    row = claim_row(built.edi_835, built.edi_837)
    assert row["service_from"] == date(2026, 1, 5) and row["received_date"] == date(2026, 10, 10)
    assert row["delay_reason"] == "7"
    with pytest.raises(ValueError, match="before the service date"):
        build_claim(_new(service_date=date(2026, 5, 1), received_date=date(2026, 4, 1)))


def test_prior_auth_extras():
    assert claim_row(**_pair(build_claim(_new(carc="197"))))["prior_auth"] is None        # default: absent
    with_auth = claim_row(**_pair(build_claim(_new(carc="197", auth_on_claim=True))))
    assert with_auth["prior_auth"].startswith("AUTH")
    explicit = build_claim(_new(carc="197", prior_auth_number="AUTH12345678"))
    assert _hdr(explicit)["ec_PriorAuthorization"] == "AUTH12345678"
    assert explicit.edi_837["service_lines"][0]["cd_PriorAuthNo"] == "AUTH12345678"
    # A commercial procedure denied for another reason has an auth by default; Medicare does not.
    assert _hdr(build_claim(_new(carc="50")))["ec_PriorAuthorization"].startswith("AUTH")
    assert _hdr(build_claim(_new(payer="Medicare Part B", carc="50")))["ec_PriorAuthorization"] == ""


@pytest.mark.parametrize("rarc, field", [("N290", "ec_RendProvNPI"), ("M76", "ec_PrincipalDiagnosis")])
def test_missing_information_blanks_the_rarc_field(rarc, field):
    built = build_claim(_new(cpt="99213", carc="16", rarc=rarc))
    assert _hdr(built)[field] == ""
    assert built.edi_835["service_lines"][0]["pcl_RemarkCodes"] == rarc
    kept = build_claim(_new(cpt="99213", carc="16", rarc=rarc, blank_rarc_field=False))
    assert _hdr(kept)[field] != ""


def test_unknown_rarc_noted_not_blanked():
    built = build_claim(_new(cpt="99213", carc="16", rarc="N999"))
    assert _hdr(built)["ec_RendProvNPI"] == BUILT_RENDERING_NPI
    assert any("N999" in n for n in built.notes)


def test_duplicate_frequency():
    assert _hdr(build_claim(_new(carc="18", frequency="7")))["ec_ClaimFrequency"] == "7"
    assert _hdr(build_claim(_new(carc="18")))["ec_ClaimFrequency"] == "1"


def test_existing_patient_defaults_come_from_their_record():
    proc_day = date(2025, 6, 2)
    ctx = PatientContext("MBR7", Payer.CIGNA, "Ravi", "Iyer", [
        PastClaim("C1", "99213", "M17.12", date(2025, 2, 3), "1111111111", "2222222222", 150.0),
        PastClaim("C2", "97110", "M17.12", date(2025, 3, 3), "3333333333", "4444444444", 200.0),
        PastClaim("C3", "27447", "M17.12", proc_day, "5555555555", "6666666666", 31000.0),
    ])
    built = build_claim(BuildSpec(patient_id="MBR7", payer="Cigna", cpt="27447", carc="50"), ctx)
    row = claim_row(built.edi_835, built.edi_837)
    assert row["service_from"] == proc_day                 # their actual procedure date
    assert row["principal_diagnosis"] == "M17.12"          # their diagnosis, so history links
    assert row["rendering_npi"] == "5555555555" and row["amount"] == 31000.0
    assert row["patient_first"] == "Ravi" and row["subscriber_id"] == "MBR7"

    # No procedure on record yet: one week after the last related visit.
    ctx2 = PatientContext("MBR7", Payer.CIGNA, "Ravi", "Iyer", ctx.claims[:2])
    built2 = build_claim(BuildSpec(patient_id="MBR7", payer="Cigna", cpt="27447", carc="50"), ctx2)
    assert _hdr(built2)["ec_ServiceDateFrom"] == "2025-03-10"


def test_received_date_follows_the_anchor_claim():
    """Reusing a stored claim's service date: the build is received 30 days after the stored claim."""
    proc_day = date(2025, 6, 2)
    ctx = PatientContext("MBR7", Payer.CIGNA, "Ravi", "Iyer", [
        PastClaim("C3", "27447", "M17.12", proc_day, "5555555555", "6666666666", 31000.0, date(2025, 7, 20)),
        # stored duplicate of C3: same date, received later -> it must be the anchor
        PastClaim("C9", "27447", "M17.12", proc_day, "5555555555", "6666666666", 31000.0, date(2025, 8, 25)),
    ])
    built = build_claim(BuildSpec(patient_id="MBR7", payer="Cigna", cpt="27447", carc="18"), ctx)
    assert built.edi_835["claim"]["pc_ReceivedDate"] == "2025-09-24"       # C9 received + 30
    assert any("30 days after the existing claim C9" in n for n in built.notes)

    # Anchor with no known received date: nothing to stay after, plain service + 14.
    unknown = PatientContext("MBR7", Payer.CIGNA, "Ravi", "Iyer", [
        PastClaim("C3", "27447", "M17.12", proc_day, "5555555555", "6666666666", 31000.0)])
    built = build_claim(BuildSpec(patient_id="MBR7", payer="Cigna", cpt="27447", carc="18"), unknown)
    assert built.edi_835["claim"]["pc_ReceivedDate"] == "2025-06-16"

    # An explicit received date always wins.
    built = build_claim(BuildSpec(patient_id="MBR7", payer="Cigna", cpt="27447", carc="18",
                                  received_date=date(2025, 6, 10)), ctx)
    assert built.edi_835["claim"]["pc_ReceivedDate"] == "2025-06-10"

    # A different service date is not a reuse of the anchor: plain service + 14.
    built = build_claim(BuildSpec(patient_id="MBR7", payer="Cigna", cpt="27447", carc="18",
                                  service_date=date(2025, 10, 1)), ctx)
    assert built.edi_835["claim"]["pc_ReceivedDate"] == "2025-10-15"


async def test_carc18_build_is_received_after_every_stored_claim_it_could_duplicate(seeded_db_url):
    """
    Review finding: for every patient with a stored procedure claim, a CARC-18
    build (which reuses that claim's service date) must be received strictly
    after every stored claim with the same subscriber + CPT + service date.
    Otherwise the duplicate check (stage 2), which looks for an earlier claim
    received earlier, would miss the original.
    """
    from sqlalchemy import select

    from app.core.procedures import PROCEDURES
    from app.db.models import Claim

    family_cpts = sorted(c for c, p in PROCEDURES.items() if p.family)
    engine = make_engine(seeded_db_url)
    builds = old_rule_misses = 0
    bad = []
    try:
        async with make_session_factory(engine)() as session:
            pairs = (await session.execute(
                select(Claim.subscriber_id, Claim.cpt).where(Claim.cpt.in_(family_cpts))
                .distinct().order_by(Claim.subscriber_id, Claim.cpt))).all()
            for sub, cpt in pairs:
                ctx = await queries.load_patient_context(session, sub)
                built = build_claim(BuildSpec(patient_id=sub, payer=ctx.payer.value, cpt=cpt, carc="18"), ctx)
                row = claim_row(built.edi_835, built.edi_837)
                stored = [c.received_date for c in ctx.claims
                          if c.cpt == cpt and c.service_from == row["service_from"]]
                builds += 1
                assert stored, (sub, cpt)            # the build did reuse a stored claim's date
                if row["service_from"] + timedelta(days=14) <= max(stored):
                    old_rule_misses += 1             # what the old default (service + 14) would have got wrong
                if not row["received_date"] > max(stored):
                    bad.append((sub, cpt, row["received_date"], max(stored)))
    finally:
        await engine.dispose()

    print(f"CARC-18 builds on stored procedure claims: {builds}; "
          f"old default (service + 14) received on/before a stored claim: {old_rule_misses}; "
          f"new default violations: {len(bad)}")
    assert builds > 0
    assert bad == []


def _pair(built):
    return {"edi_835": built.edi_835, "edi_837": built.edi_837}


# ── builder + database: the Cigna "gap" example case (CLAUDE.md §12) ───────

async def test_cigna_gap_build_spec_sees_the_patients_real_history(seeded_db_url, dataset):
    """
    A Cigna knee/hip patient with >=13 weeks of conservative care but <6 weeks
    of formal PT, built with their surgery CPT + CARC 50, must land on their
    real procedure date so the history check sees the same visits.
    """
    gap = next(r for r in dataset
               if r["ground_truth"].get("patient_payer") == "CIGNA"
               and r["ground_truth"].get("procedure_family") in {"knee_replacement", "hip_replacement"}
               and r["ground_truth"]["conservative_weeks"] >= 13 and r["ground_truth"]["formal_pt_weeks"] < 6)
    hdr = gap["edi_837"]["claim_header"]
    family = ProcedureFamily(gap["ground_truth"]["procedure_family"])

    engine = make_engine(seeded_db_url)
    try:
        async with make_session_factory(engine)() as session:
            ctx = await queries.load_patient_context(session, hdr["ec_SubscriberID"])
            built = build_claim(BuildSpec(patient_id=hdr["ec_SubscriberID"], payer="Cigna",
                                          cpt=gap["edi_837"]["service_lines"][0]["cd_ProcedureCode"],
                                          carc="50"), ctx)
            row = claim_row(built.edi_835, built.edi_837)
            visits = await queries.get_conservative_history(session, row["subscriber_id"], family,
                                                            row["service_from"])
    finally:
        await engine.dispose()

    assert row["service_from"].isoformat() == hdr["ec_ServiceDateFrom"]
    # The stored procedure claim's own diagnosis may be blank (an M76 denial can
    # blank it), so the builder takes the diagnosis from the patient's visits.
    assert row["principal_diagnosis"] in {v.principal_diagnosis for v in visits}
    weeks = (row["service_from"] - min(v.service_from for v in visits)).days // 7
    assert weeks == gap["ground_truth"]["conservative_weeks"]
