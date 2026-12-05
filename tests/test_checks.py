"""Deterministic checks (CLAUDE.md §8) and their agreement with ground truth (§14 stage 2)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

from app.checks import duplicate, medical_necessity, missing_information, no_check, prior_auth, timely_filing
from app.checks.runner import decide, gather_facts
from app.checks.types import (DuplicateFacts, ExtractedRules, MedicalNecessityFacts, MissingInfoFacts,
                              RarcFieldStatus, TimelyFilingFacts)
from app.core.claim_builder import BuildSpec, build_claim
from app.core.enums import DenialCategory, Verdict
from app.db import queries
from app.db.extract import claim_row, orm_to_row
from app.db.session import make_engine, make_session_factory
from app.eval.checks_eval import confusion, evaluate_denials

V = Verdict


@pytest.fixture
async def session(seeded_db_url):
    engine = make_engine(seeded_db_url)
    async with make_session_factory(engine)() as s:
        yield s
    await engine.dispose()


def _print_confusion(rows, title):
    print(f"\n{title}")
    for category, counts in sorted(confusion(rows).items()):
        total = sum(counts.values())
        agree = sum(n for (e, p), n in counts.items() if e == p)
        print(f"  {category}: {agree}/{total} agree")
        for (expected, predicted), n in sorted(counts.items()):
            print(f"    expected={expected:<22} predicted={predicted:<22} n={n}")


# ── timely filing ─────────────────────────────────────────────────────────

def _tf(days, delay=None):
    return TimelyFilingFacts(date(2025, 1, 1), None, days, delay)


@pytest.mark.parametrize("facts, rules, verdict", [
    (_tf(278), ExtractedRules(filing_limit_days=None), V.NEEDS_HUMAN_REVIEW),      # limit not stated
    (_tf(278), None, V.NEEDS_HUMAN_REVIEW),                                         # nothing extracted
    (_tf(278, "7"), ExtractedRules(filing_limit_days=90), V.NEEDS_HUMAN_REVIEW),    # delay reason -> exception may apply
    (_tf(278), ExtractedRules(filing_limit_days=90), V.VALID_DENIAL),
    (_tf(91), ExtractedRules(filing_limit_days=90), V.VALID_DENIAL),
    (_tf(90), ExtractedRules(filing_limit_days=90), V.PROBABLE_PAYER_ERROR),        # exactly at the limit is on time
    (_tf(12), ExtractedRules(filing_limit_days=90), V.PROBABLE_PAYER_ERROR),
    (_tf(None), ExtractedRules(filing_limit_days=90), V.NEEDS_HUMAN_REVIEW),        # a date is missing
])
def test_timely_filing_verdicts(facts, rules, verdict):
    result = timely_filing.decide(facts, rules)
    assert result.verdict == verdict
    assert timely_filing.SECONDARY_PAYER_CAVEAT in result.caveats     # on every timely-filing output


def test_timely_filing_reason_line():
    result = timely_filing.decide(_tf(278), ExtractedRules(filing_limit_days=90, source="Cigna filing page"))
    assert result.line == "valid_denial — filed 278 days after service; limit 90 days (Cigna filing page)"


def test_timely_filing_gather():
    facts = timely_filing.gather({"service_from": date(2025, 1, 1), "received_date": date(2025, 4, 2),
                                  "delay_reason": None})
    assert facts.days_to_file == 91 and facts.delay_reason is None


# ── prior auth ────────────────────────────────────────────────────────────

def test_prior_auth():
    present = prior_auth.decide(prior_auth.gather({"prior_auth": "AUTH12345678"}))
    assert present.verdict == V.PROBABLE_PAYER_ERROR and "AUTH12345678" in present.reason
    absent = prior_auth.decide(prior_auth.gather({"prior_auth": None}))
    assert absent.verdict == V.VALID_DENIAL
    assert absent.actions == (prior_auth.CHECK_AUTH_ON_FILE,)


# ── medical necessity ─────────────────────────────────────────────────────

def test_history_weeks_arithmetic():
    proc = date(2024, 10, 9)
    visits = [(date(2024, 7, 10), "99214"), (date(2024, 7, 14), "97110"), (date(2024, 7, 19), "97140"),
              (date(2024, 7, 20), "97110")]       # 07-19 and 07-20 are the same ISO week
    assert medical_necessity.history_weeks(visits, proc) == (13, 2, date(2024, 7, 10))
    assert medical_necessity.history_weeks([], proc) == (0, 0, None)
    # 6 days short of a full week rounds down
    assert medical_necessity.history_weeks([(date(2024, 10, 3), "99213")], proc)[0] == 0


def _mn(weeks=13, pt=3, visits=5, family="knee_replacement"):
    return MedicalNecessityFacts("27447", family, date(2025, 1, 1), visits, date(2024, 10, 1), weeks, pt)


@pytest.mark.parametrize("facts, rules, verdict", [
    (_mn(family=None), ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6), V.NEEDS_HUMAN_REVIEW),        # no coverage policy for the CPT
    (_mn(visits=0, weeks=0, pt=0), ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6), V.NEEDS_HUMAN_REVIEW),   # no history rows
    (_mn(), ExtractedRules(coverage_found=False, min_weeks=12, min_formal_pt_weeks=6), V.NEEDS_HUMAN_REVIEW),                   # no coverage chunk passed
    (_mn(), None, V.NEEDS_HUMAN_REVIEW),
    (_mn(), ExtractedRules(coverage_found=True, min_weeks=None, min_formal_pt_weeks=None), V.NEEDS_HUMAN_REVIEW),               # thresholds not stated
    (_mn(), ExtractedRules(coverage_found=True, min_weeks=None, min_formal_pt_weeks=6), V.NEEDS_HUMAN_REVIEW),                  # PT alone is not enough
    # The "gap" pattern: 13 weeks of care, 3 weeks of formal PT
    (_mn(13, 3), ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6), V.VALID_DENIAL),                     # Aetna-style rule fails
    (_mn(13, 3), ExtractedRules(coverage_found=True, min_weeks=13, min_formal_pt_weeks=None), V.PROBABLE_PAYER_ERROR),          # Cigna-style rule passes
    (_mn(12, 6), ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6), V.PROBABLE_PAYER_ERROR),             # exactly at both thresholds
    (_mn(11, 9), ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6), V.VALID_DENIAL),
    (_mn(6, 0), ExtractedRules(coverage_found=True, min_weeks=6, min_formal_pt_weeks=None), V.PROBABLE_PAYER_ERROR),            # lumbar MRI
    (_mn(5, 0), ExtractedRules(coverage_found=True, min_weeks=6, min_formal_pt_weeks=None), V.VALID_DENIAL),
])
def test_medical_necessity_verdicts(facts, rules, verdict):
    assert medical_necessity.decide(facts, rules).verdict == verdict


def test_medical_necessity_reason_line():
    result = medical_necessity.decide(_mn(13, 3), ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6, source="Aetna CPB 0660"))
    assert result.line == ("valid_denial — 13 weeks of conservative care, 3 weeks of formal PT; policy requires "
                           "at least 12 weeks of conservative care, including at least 6 weeks of formal "
                           "physical therapy (Aetna CPB 0660)")


async def test_medical_necessity_gather_uses_the_history(session, dataset):
    r = next(r for r in dataset if r["ground_truth"].get("procedure_family") and not r["was_paid"]
             and r["ground_truth"]["denial_category"] == "medical_necessity")
    facts = await medical_necessity.gather(session, orm_to_row(await queries.get_claim(
        session, r["edi_835"]["claim"]["pc_ClaimID"])))
    assert facts.conservative_weeks == r["ground_truth"]["conservative_weeks"]
    assert facts.formal_pt_weeks == r["ground_truth"]["formal_pt_weeks"]
    assert facts.visit_count == len(facts.visit_claim_ids) > 0


async def test_new_patient_medical_necessity_is_review(session):
    built = build_claim(BuildSpec(patient_id="new", payer="Aetna", cpt="27447", carc="50"))
    facts = await gather_facts(session, claim_row(built.edi_835, built.edi_837))
    assert facts.visit_count == 0
    result = decide(facts, ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6))
    assert result.verdict == V.NEEDS_HUMAN_REVIEW and "no conservative-care history" in result.reason


# ── duplicate ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("facts, verdict", [
    (DuplicateFacts("1", (), "SYN-1", date(2025, 1, 1)), V.VALID_DENIAL),
    (DuplicateFacts("7", (), "SYN-1", date(2025, 1, 1)), V.PROBABLE_PAYER_ERROR),
    (DuplicateFacts("7", (), None, None), V.PROBABLE_PAYER_ERROR),
    (DuplicateFacts("1", (), None, None), V.PROBABLE_PAYER_ERROR),
    (DuplicateFacts("8", (), "SYN-1", date(2025, 1, 1)), V.NEEDS_HUMAN_REVIEW),
    (DuplicateFacts("1", ("rendering_npi",), None, None), V.NEEDS_HUMAN_REVIEW),
])
def test_duplicate_verdicts(facts, verdict):
    assert duplicate.decide(facts).verdict == verdict


async def test_duplicate_gather_finds_the_original(session, dataset):
    copy = next(r for r in dataset if r["ground_truth"]["scenario"] == "exact_duplicate")
    claim = await queries.get_claim(session, copy["edi_835"]["claim"]["pc_ClaimID"])
    facts = await duplicate.gather(session, orm_to_row(claim))
    assert facts.prior_claim_id == copy["ground_truth"]["duplicate_of"]
    assert facts.prior_received < claim.received_date


async def test_built_duplicate_finds_the_stored_claim(session, dataset):
    """With the stage-1 review fix, a CARC-18 build on a stored procedure finds that claim."""
    r = next(r for r in dataset if r["ground_truth"].get("procedure_family"))
    hdr = r["edi_837"]["claim_header"]
    ctx = await queries.load_patient_context(session, hdr["ec_SubscriberID"])
    built = build_claim(BuildSpec(patient_id=hdr["ec_SubscriberID"], payer=ctx.payer.value,
                                  cpt=r["edi_837"]["service_lines"][0]["cd_ProcedureCode"], carc="18"), ctx)
    facts = await gather_facts(session, claim_row(built.edi_835, built.edi_837))
    assert facts.prior_claim_id is not None
    assert decide(facts).verdict == V.VALID_DENIAL


# ── missing information ───────────────────────────────────────────────────

def _rs(rarc, known=True, empty=True, field="ec_RendProvNPI"):
    return RarcFieldStatus(rarc, known, field if known else None, empty if known else None)


@pytest.mark.parametrize("statuses, verdict", [
    ((_rs("N290", empty=True),), V.VALID_DENIAL),
    ((_rs("N290", empty=False),), V.PROBABLE_PAYER_ERROR),
    ((_rs("N999", known=False),), V.NEEDS_HUMAN_REVIEW),
    ((), V.NEEDS_HUMAN_REVIEW),
    ((_rs("N290", empty=False), _rs("N999", known=False)), V.NEEDS_HUMAN_REVIEW),
    ((_rs("N290", empty=True), _rs("N999", known=False)), V.VALID_DENIAL),
])
def test_missing_information_verdicts(statuses, verdict):
    assert missing_information.decide(MissingInfoFacts(statuses)).verdict == verdict


def test_missing_information_gather_reads_the_raw_837():
    row = {"rarcs": "N290,M76", "raw_837": {"claim_header": {"ec_RendProvNPI": "", "ec_PrincipalDiagnosis": "M17.11"}}}
    facts = missing_information.gather(row)
    assert [(s.rarc, s.field_empty) for s in facts.rarcs] == [("N290", True), ("M76", False)]


# ── categories without a check ────────────────────────────────────────────

@pytest.mark.parametrize("category", [DenialCategory.NON_COVERED, DenialCategory.PATIENT_ELIGIBILITY,
                                      DenialCategory.CODING_ERROR, DenialCategory.CONTRACTUAL,
                                      DenialCategory.OTHER])
def test_no_check_categories_are_review(category):
    result = no_check.decide(no_check.gather(category, "96"))
    assert result.verdict == V.NEEDS_HUMAN_REVIEW and result.actions


def test_non_covered_says_what_to_check():
    result = no_check.decide(no_check.gather(DenialCategory.NON_COVERED, "96"))
    assert "benefit document or run an eligibility inquiry" in result.actions[0]


# ── ground truth (acceptance) ─────────────────────────────────────────────

async def test_no_llm_checks_match_ground_truth_100_percent(session, dataset):
    """CLAUDE.md §14 stage 2: prior_auth, duplicate, missing_information agree on 100% of denials."""
    rows = await evaluate_denials(session, dataset, ["prior_auth", "duplicate", "missing_information"])
    _print_confusion(rows, "Checks needing no LLM vs ground truth:")
    assert {r.category for r in rows} == {"prior_auth", "duplicate", "missing_information"}
    assert len(rows) == 150 + 155 + 161
    wrong = [(r.claim_id, r.scenario, r.expected, r.predicted, r.reason) for r in rows if r.expected != r.predicted]
    assert wrong == []


async def test_threshold_checks_match_ground_truth_with_hand_supplied_rules(session, dataset):
    """Timely filing and medical necessity, with the thresholds CLAUDE.md §5 says the corpus states."""
    rows = await evaluate_denials(session, dataset, ["timely_filing", "medical_necessity"])
    _print_confusion(rows, "Timely filing and medical necessity (hand-supplied corpus thresholds) vs ground truth:")
    assert len(rows) == 219 + 80
    wrong = [(r.claim_id, r.scenario, r.expected, r.predicted, r.reason) for r in rows if r.expected != r.predicted]
    assert wrong == []


async def test_all_denials_match_ground_truth(session, dataset):
    rows = await evaluate_denials(session, dataset)
    _print_confusion(rows, "All 878 denials vs ground truth:")
    assert len(rows) == 878
    assert all(r.expected == r.predicted for r in rows)


def test_pipeline_code_never_imports_the_eval_module():
    """Ground truth must stay out of the analysis (CLAUDE.md §12)."""
    reads_ground_truth = re.compile(r"""\[\s*["']ground_truth["']|get\(\s*["']ground_truth["']""")
    for path in Path("app").rglob("*.py"):
        if path.parts[1] in {"eval", "data"}:          # the evaluation helpers and the generator itself
            continue
        text = path.read_text(encoding="utf-8")
        assert "app.eval" not in text, path
        assert not reads_ground_truth.search(text), path
