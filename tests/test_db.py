"""Database: seeding, row extraction, and the patient-history query."""

from __future__ import annotations

from collections import defaultdict
from datetime import date

import pytest
from sqlalchemy import func, inspect, select

from app.core.enums import ProcedureFamily
from app.core.procedures import CONSERVATIVE_CARE_CPTS, DIAGNOSIS_FAMILIES
from app.db import queries
from app.db.extract import claim_row, row_from_record
from app.db.models import Claim
from app.db.session import make_engine, make_session_factory


@pytest.fixture
async def session(seeded_db_url):
    engine = make_engine(seeded_db_url)
    async with make_session_factory(engine)() as s:
        yield s
    await engine.dispose()


def _hdr(r):
    return r["edi_837"]["claim_header"]


# ── seeding ───────────────────────────────────────────────────────────────

async def test_seeding_loads_every_generated_claim(session, dataset):
    n = await session.scalar(select(func.count()).select_from(Claim))
    assert n == len(dataset) == 6095
    ids = set((await session.scalars(select(Claim.claim_id))).all())
    assert ids == {r["edi_835"]["claim"]["pc_ClaimID"] for r in dataset}
    assert await session.scalar(select(func.count(func.distinct(Claim.subscriber_id)))) == 400
    assert await session.scalar(select(func.count()).select_from(Claim).where(Claim.was_paid.is_(False))) == 878


async def test_ground_truth_is_not_stored(session):
    def column_names(sync_session):
        return [c["name"] for c in inspect(sync_session.bind).get_columns("claims")]

    cols = await session.run_sync(column_names)
    assert not any("truth" in c or "scenario" in c or "verdict" in c for c in cols)
    claim = (await session.scalars(select(Claim).limit(1))).one()
    assert "ground_truth" not in claim.raw_835 and "ground_truth" not in claim.raw_837


async def test_indexes_exist(session):
    def index_names(sync_session):
        return {i["name"] for i in inspect(sync_session.bind).get_indexes("claims")}

    names = await session.run_sync(index_names)
    assert {"ix_claims_subscriber_id", "ix_claims_payer", "ix_claims_carc", "ix_claims_cpt"} <= names


async def test_stored_fields_match_the_record(session, dataset):
    """Spot-check one record of each denial scenario: every flat column agrees with the raw EDI."""
    seen = {}
    for r in dataset:
        seen.setdefault(r["ground_truth"]["scenario"], r)
    for scenario, r in seen.items():
        row = await queries.get_claim(session, r["edi_835"]["claim"]["pc_ClaimID"])
        h = _hdr(r)
        assert row.payer in {"AETNA", "CIGNA", "UHC", "MEDICARE"}
        assert row.payer_name == h["ec_PayerName"]
        assert row.carc == r["edi_835"]["adjustments"][0]["pcla_AdjustmentReason"], scenario
        assert row.cpt == r["edi_837"]["service_lines"][0]["cd_ProcedureCode"]
        assert row.subscriber_id == h["ec_SubscriberID"]
        assert row.service_from == date.fromisoformat(h["ec_ServiceDateFrom"])
        assert row.received_date == date.fromisoformat(r["edi_835"]["claim"]["pc_ReceivedDate"])
        assert row.prior_auth == (h["ec_PriorAuthorization"] or None)
        assert row.delay_reason == (h["ec_DelayReasonCode"] or None)
        assert row.frequency == h["ec_ClaimFrequency"]
        assert row.rendering_npi == (h["ec_RendProvNPI"] or None)
        assert row.principal_diagnosis == (h["ec_PrincipalDiagnosis"] or None)
        assert row.rarcs == (r["edi_835"]["service_lines"][0]["pcl_RemarkCodes"] or None)
        assert row.was_paid == r["was_paid"] and row.outcome == r["outcome"]
        assert row.appeal_outcome == r["appeal_outcome"]


def test_blank_fields_become_null(dataset):
    r = next(r for r in dataset if r["ground_truth"]["scenario"] == "missing_field"
             and _hdr(r)["ec_RendProvNPI"] == "")
    row = row_from_record(r)
    assert row["rendering_npi"] is None and row["rarcs"] == "N290"


def test_main_carc_is_largest_adjustment(dataset):
    r = next(r for r in dataset if not r["was_paid"])
    e835 = {**r["edi_835"], "adjustments": [
        {"pcla_AdjustmentGroup": "PR", "pcla_AdjustmentReason": "2", "pcla_AdjustmentAmount": 10.0},
        {"pcla_AdjustmentGroup": "CO", "pcla_AdjustmentReason": "050", "pcla_AdjustmentAmount": 900.0},
    ]}
    assert claim_row(e835, r["edi_837"])["carc"] == "50"


def test_was_paid_inferred_from_status_for_raw_claims(dataset):
    r = next(r for r in dataset if not r["was_paid"])
    assert claim_row(r["edi_835"], r["edi_837"])["was_paid"] is False


# ── queries ───────────────────────────────────────────────────────────────

async def test_patient_claims_query(session, dataset):
    sub = _hdr(dataset[0])["ec_SubscriberID"]
    expected = {r["edi_835"]["claim"]["pc_ClaimID"] for r in dataset if _hdr(r)["ec_SubscriberID"] == sub}
    claims = await queries.get_patient_claims(session, sub)
    assert {c.claim_id for c in claims} == expected
    assert [c.service_from for c in claims] == sorted(c.service_from for c in claims)


def _expected_history(dataset, sub, family, before):
    """Independent recomputation from the raw records, same definition as CLAUDE.md §8."""
    return {r["edi_835"]["claim"]["pc_ClaimID"] for r in dataset
            if _hdr(r)["ec_SubscriberID"] == sub
            and _hdr(r)["ec_PrincipalDiagnosis"] in DIAGNOSIS_FAMILIES[family]
            and r["edi_837"]["service_lines"][0]["cd_ProcedureCode"] in CONSERVATIVE_CARE_CPTS
            and date.fromisoformat(_hdr(r)["ec_ServiceDateFrom"]) < before}


async def test_history_query_for_one_patient_returns_their_visits(session, dataset):
    proc = next(r for r in dataset if r["ground_truth"].get("procedure_family") == "knee_replacement"
                and r["ground_truth"]["conservative_weeks"] >= 12 and r["ground_truth"]["formal_pt_weeks"] > 0)
    sub = _hdr(proc)["ec_SubscriberID"]
    before = date.fromisoformat(_hdr(proc)["ec_ServiceDateFrom"])
    visits = await queries.get_conservative_history(session, sub, ProcedureFamily.KNEE_REPLACEMENT, before)

    assert len(visits) > 0
    assert {v.claim_id for v in visits} == _expected_history(dataset, sub, ProcedureFamily.KNEE_REPLACEMENT, before)
    assert all(v.subscriber_id == sub and v.service_from < before for v in visits)
    assert {v.cpt for v in visits} & {"97110", "97140"}         # formal PT is among them
    weeks = (before - min(v.service_from for v in visits)).days // 7
    assert weeks == proc["ground_truth"]["conservative_weeks"]


async def test_history_query_matches_ground_truth_for_all_procedures(session, dataset):
    """
    For every one of the 462 procedure claims, the visits returned by the query
    give the generator's conservative_weeks and formal_pt_weeks. (The week
    arithmetic itself belongs to the stage-2 check; it is recomputed here only
    to prove the query returns the right rows.)
    """
    procs = [r for r in dataset if "procedure_family" in r["ground_truth"]]
    assert len(procs) == 462
    wrong = []
    for r in procs:
        family = ProcedureFamily(r["ground_truth"]["procedure_family"])
        before = date.fromisoformat(_hdr(r)["ec_ServiceDateFrom"])
        visits = await queries.get_conservative_history(session, _hdr(r)["ec_SubscriberID"], family, before)
        weeks = (before - min(v.service_from for v in visits)).days // 7 if visits else 0
        pt_weeks = len({v.service_from.isocalendar()[:2] for v in visits if v.cpt in {"97110", "97140"}})
        if (weeks, pt_weeks) != (r["ground_truth"]["conservative_weeks"], r["ground_truth"]["formal_pt_weeks"]):
            wrong.append(r["edi_835"]["claim"]["pc_ClaimID"])
    assert wrong == []


async def test_history_query_ignores_other_families_and_later_visits(session, dataset):
    proc = next(r for r in dataset if r["ground_truth"].get("procedure_family") == "lumbar_mri"
                and r["ground_truth"]["conservative_weeks"] > 0)
    sub = _hdr(proc)["ec_SubscriberID"]
    before = date.fromisoformat(_hdr(proc)["ec_ServiceDateFrom"])
    # Wrong family -> only that family's visits (likely none).
    knee = await queries.get_conservative_history(session, sub, ProcedureFamily.KNEE_REPLACEMENT, before)
    assert all(v.principal_diagnosis in DIAGNOSIS_FAMILIES[ProcedureFamily.KNEE_REPLACEMENT] for v in knee)
    # Cut-off at the earliest visit -> nothing strictly before it.
    visits = await queries.get_conservative_history(session, sub, ProcedureFamily.LUMBAR_MRI, before)
    first = min(v.service_from for v in visits)
    assert await queries.get_conservative_history(session, sub, ProcedureFamily.LUMBAR_MRI, first) == []


async def test_find_claims_filters(session):
    rows = await queries.find_claims(session, payer="CIGNA", carc="29", denied=True, limit=1000)
    assert rows and all(r.payer == "CIGNA" and r.carc == "29" and not r.was_paid for r in rows)
    paid = await queries.find_claims(session, denied=False, limit=50)
    assert all(r.was_paid for r in paid)


async def test_load_patient_context(session, dataset):
    by_sub = defaultdict(list)
    for r in dataset:
        by_sub[_hdr(r)["ec_SubscriberID"]].append(r)
    sub, records = next(iter(by_sub.items()))
    ctx = await queries.load_patient_context(session, sub)
    assert ctx.subscriber_id == sub
    assert ctx.payer.value == {"Aetna": "AETNA", "Cigna": "CIGNA", "UnitedHealthcare": "UHC",
                               "Medicare Part B": "MEDICARE"}[_hdr(records[0])["ec_PayerName"]]
    assert len(ctx.claims) == len(records)
    assert ctx.first_name == records[0]["edi_835"]["claim"]["pc_PatientFirst"]
    assert await queries.load_patient_context(session, "MBR-DOES-NOT-EXIST") is None
