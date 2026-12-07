"""Recovery statistics (CLAUDE.md §9): fallback levels, 8-claim minimum, pending exclusion, small sample."""

from __future__ import annotations

import itertools

import pytest
from sqlalchemy import insert

from app.db.models import Claim
from app.db.session import create_tables, make_engine, make_session_factory
from app.stats.recovery import MIN_FINISHED, SMALL_SAMPLE, RecoveryEstimate, StatsLevel, recovery_estimate

_ids = itertools.count(1)


def _rows(n, *, payer="AETNA", carc="50", cpt="27447", outcome="recovered", was_paid=False):
    return [{"claim_id": f"T-{next(_ids):05d}", "payer": payer, "carc": carc, "cpt": cpt, "amount": 100.0,
             "paid": 0.0, "was_paid": was_paid, "outcome": outcome, "appeal_submitted": False,
             "raw_835": {}, "raw_837": {}} for _ in range(n)]


@pytest.fixture
async def make_db(tmp_path):
    """Returns an async function: rows -> open session on a fresh database with exactly those rows."""
    engines = []

    async def _make(rows):
        engine = make_engine(f"sqlite+aiosqlite:///{(tmp_path / f'stats{len(engines)}.db').as_posix()}")
        engines.append(engine)
        await create_tables(engine)
        if rows:
            async with engine.begin() as conn:
                await conn.execute(insert(Claim), rows)
        return make_session_factory(engine)()

    yield _make
    for e in engines:
        await e.dispose()


async def test_most_specific_level_used_when_it_has_8(make_db):
    async with await make_db(_rows(4) + _rows(4, outcome="written_off")) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447")
    assert est.level == StatsLevel.PAYER_CARC_CPT
    assert (est.recovered, est.finished) == (4, 8)
    assert est.rate == 0.5
    assert est.label == "50% (4 of 8 similar claims; same payer, denial code and procedure), small sample"


async def test_falls_back_to_payer_carc_then_carc(make_db):
    rows = (_rows(7)                                           # 7 at payer+carc+cpt: not enough
            + _rows(1, cpt="27130", outcome="written_off"))    # 8 at payer+carc
    async with await make_db(rows) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447")
    assert est.level == StatsLevel.PAYER_CARC and (est.recovered, est.finished) == (7, 8)
    assert est.levels_tried == (("payer+carc+cpt", 7), ("payer+carc", 8))

    rows = _rows(7) + _rows(1, payer="CIGNA", cpt="27130")    # only CARC-wide reaches 8
    async with await make_db(rows) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447")
    assert est.level == StatsLevel.CARC and est.finished == 8


async def test_no_estimate_below_8_everywhere(make_db):
    rows = _rows(7) + _rows(30, carc="29")                     # plenty of claims, but not with this CARC
    async with await make_db(rows) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447")
    assert est.level == StatsLevel.NONE and est.rate is None and est.percent is None
    assert est.label.startswith("no estimate: too few similar claims")
    assert est.levels_tried == (("payer+carc+cpt", 7), ("payer+carc", 7), ("carc", 7))


async def test_pending_and_paid_claims_are_excluded(make_db):
    rows = (_rows(7)
            + _rows(10, outcome="pending")                           # unfinished denials
            + _rows(10, outcome="paid", was_paid=True))              # paid claims, same codes
    async with await make_db(rows) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447")
    assert est.level == StatsLevel.NONE                               # still only 7 finished


@pytest.mark.parametrize("n, small", [(MIN_FINISHED, True), (SMALL_SAMPLE - 1, True), (SMALL_SAMPLE, False),
                                      (50, False)])
async def test_small_sample_flag(make_db, n, small):
    async with await make_db(_rows(n)) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447")
    assert est.finished == n and est.small_sample is small
    assert est.label.endswith(", small sample") is small


async def test_claim_can_be_excluded_from_its_own_cohort(make_db):
    rows = _rows(8)
    async with await make_db(rows) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447", exclude_claim_id=rows[0]["claim_id"])
    # 8 rows minus the excluded one = 7 at every level -> no estimate
    assert est.level == StatsLevel.NONE
    assert est.levels_tried == (("payer+carc+cpt", 7), ("payer+carc", 7), ("carc", 7))


async def test_percent_rounds_half_up(make_db):
    async with await make_db(_rows(1) + _rows(7, outcome="written_off")) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="50", cpt="27447")
    assert est.percent == 13 and est.label.startswith("13% (1 of 8 similar claims")


async def test_carc_code_is_normalised(make_db):
    async with await make_db(_rows(8, carc="29")) as s:
        est = await recovery_estimate(s, payer="AETNA", carc="029", cpt="27447")
    assert est.finished == 8


async def test_no_payer_or_cpt_goes_straight_to_carc(make_db):
    async with await make_db(_rows(8)) as s:
        est = await recovery_estimate(s, payer=None, carc="50", cpt=None)
    assert est.level == StatsLevel.CARC and est.levels_tried == (("carc", 8),)


async def test_estimates_on_the_generated_data(seeded_db_url, dataset):
    """Every denial in the data gets an estimate whose numbers are internally consistent."""
    engine = make_engine(seeded_db_url)
    try:
        async with make_session_factory(engine)() as s:
            for r in [r for r in dataset if not r["was_paid"]][:200]:
                c, line = r["edi_835"]["claim"], r["edi_837"]["service_lines"][0]
                payer = {"Aetna": "AETNA", "Cigna": "CIGNA", "UnitedHealthcare": "UHC",
                         "Medicare Part B": "MEDICARE"}[r["edi_835"]["payment"]["cp_PayerName"]]
                est = await recovery_estimate(s, payer=payer, carc=r["edi_835"]["adjustments"][0]["pcla_AdjustmentReason"],
                                              cpt=line["cd_ProcedureCode"], exclude_claim_id=c["pc_ClaimID"])
                if est.level != StatsLevel.NONE:
                    assert est.finished >= MIN_FINISHED and 0 <= est.recovered <= est.finished
    finally:
        await engine.dispose()


def test_statistics_sentence_for_the_explanation():
    small = RecoveryEstimate(StatsLevel.PAYER_CARC_CPT, 8, 18, True, ())
    assert small.sentence == ("8 of 18 similar denials (44%) were later paid after appeal "
                              "(same payer, denial code and procedure); small sample.")
    big = RecoveryEstimate(StatsLevel.CARC, 13, 43, False, ())
    assert big.sentence == "13 of 43 similar denials (30%) were later paid after appeal (same denial code, all payers)."
    none = RecoveryEstimate(StatsLevel.NONE, 0, 0, False, ())
    assert none.sentence.startswith("No recovery estimate")
