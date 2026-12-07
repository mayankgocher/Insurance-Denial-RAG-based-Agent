"""
Offline tests for the LLM layer (CLAUDE.md §14 stage 4), with a scripted fake client.

Covers §14's list (validation failure -> retry -> review; uncited value ->
null; invalid citation stripped; redaction removes all identifiers) and the
stage-4 carry-overs: unit conversion in code, the three formal-PT states,
quote not found -> null, wrong-procedure section ignored, participating
filing limit.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import httpx2
import openai
import pytest
from tenacity import wait_none

from app.checks import medical_necessity, timely_filing
from app.checks.types import DuplicateFacts, MedicalNecessityFacts, TimelyFilingFacts, VerdictResult
from app.core.config import Settings
from app.core.enums import DenialCategory, DocType, Payer, Verdict
from app.core.procedures import other_procedure_in_section
from app.core.routing import QueryTemplate
from app.llm.appeal import VERIFY_BANNER, AppealNotAllowed, draft_appeal
from app.llm.client import LLM, LLMError, OpenAICompatibleClient
from app.llm.explanation import explain
from app.llm.extraction import ExtractionOutcome, extract_rules, to_days, to_weeks
from app.llm.free_text import map_free_text
from app.llm.grounding import quote_in_chunk, strip_invalid_citations, value_in_quote
from app.llm.redact import MEMBER_ID, PATIENT_NAME, PROVIDER_NPI, RedactionError, Redactor
from app.llm.structured import ask_json
from app.retrieval.search import RetrievalRequest
from tests.llm_fixtures import (AETNA_KNEE, CIGNA_TOTAL_KNEE, CMS_FILING, ROW, aetna_knee_retrieval, cigna_knee_request,
                                cigna_knee_retrieval, fake_llm, filing_retrieval, necessity_reply, retrieval, value)

REDACTOR = Redactor.from_row(ROW)


def knee_facts(weeks: int, pt_weeks: int) -> MedicalNecessityFacts:
    return MedicalNecessityFacts(cpt="27447", procedure_family="knee_replacement", procedure_date=date(2026, 6, 1),
                                 visit_count=5, first_visit=date(2026, 1, 1), conservative_weeks=weeks,
                                 formal_pt_weeks=pt_weeks)


# ── client: retry only on transient errors ──────────────────────────────

_REQ = httpx2.Request("POST", "https://api.example.test/v1/chat/completions")


def _status_error(cls, code):
    return cls("boom", response=httpx2.Response(code, request=_REQ), body=None)


class _FakeSDK:
    def __init__(self, outcomes):
        self.outcomes, self.kwargs = list(outcomes), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.kwargs.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(model="m", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                               choices=[SimpleNamespace(message=SimpleNamespace(content=out))])


def _client(outcomes, attempts=3):
    sdk = _FakeSDK(outcomes)
    settings = Settings(_env_file=None, llm_api_key="sk-test-SECRET", llm_model="m")
    return OpenAICompatibleClient(settings, sdk_client=sdk, wait=wait_none(), max_attempts=attempts), sdk


@pytest.mark.parametrize("error", [_status_error(openai.RateLimitError, 429), openai.APITimeoutError(request=_REQ),
                                   openai.APIConnectionError(request=_REQ)])
def test_transient_errors_are_retried(error):
    client, sdk = _client([error, '{"ok": 1}'])
    reply = client.complete([{"role": "user", "content": "hi"}], temperature=0, json_mode=True)
    assert reply.text == '{"ok": 1}' and reply.attempts == 2 and len(sdk.kwargs) == 2
    assert sdk.kwargs[0]["response_format"] == {"type": "json_object"} and sdk.kwargs[0]["temperature"] == 0


def test_transient_errors_give_up_after_max_attempts():
    client, sdk = _client([_status_error(openai.RateLimitError, 429)] * 3, attempts=3)
    with pytest.raises(LLMError, match="after 3 attempts"):
        client.complete([{"role": "user", "content": "hi"}], temperature=0, json_mode=False)
    assert len(sdk.kwargs) == 3


@pytest.mark.parametrize("error", [_status_error(openai.AuthenticationError, 401),
                                   _status_error(openai.BadRequestError, 400)])
def test_auth_and_bad_request_are_not_retried_and_do_not_leak_the_key(error):
    client, sdk = _client([error, '{"never": 1}'])
    with pytest.raises(LLMError) as info:
        client.complete([{"role": "user", "content": "hi"}], temperature=0, json_mode=True)
    assert len(sdk.kwargs) == 1
    assert "SECRET" not in str(info.value) and info.value.__cause__ is None


def test_client_refuses_to_start_without_key():
    with pytest.raises(LLMError):
        OpenAICompatibleClient(Settings(_env_file=None, llm_api_key="", llm_model=""))


# ── redaction ───────────────────────────────────────────────────────────

def test_redactor_replaces_and_restores_identifiers():
    text = "Will Tanaka (member MBR100000078) saw NPI 1234567893; billed by 1987654321. TANAKA, will"
    red = REDACTOR.redact(text)
    for secret in ("MBR100000078", "1234567893", "1987654321", "Tanaka", "Will Tanaka"):
        assert secret not in red
    assert red.startswith(f"{PATIENT_NAME} (member {MEMBER_ID}) saw NPI {PROVIDER_NPI}")
    REDACTOR.assert_clean(red)
    assert REDACTOR.restore(f"Dear payer, re {PATIENT_NAME}, ID {MEMBER_ID}") == \
        "Dear payer, re Will Tanaka, ID MBR100000078"


def test_single_name_part_is_case_sensitive_so_ordinary_words_survive():
    red = REDACTOR.redact("The payer will review. Will is the patient.")
    assert red == f"The payer will review. {PATIENT_NAME} is the patient."


def test_assert_clean_raises_on_a_leftover_identifier():
    with pytest.raises(RedactionError):
        REDACTOR.assert_clean("member MBR100000078")


def test_every_message_is_redacted_before_the_client_sees_it():
    llm, client = fake_llm('{"a": 1}')
    llm.call("t", [{"role": "system", "content": "Patient Will Tanaka"},
                   {"role": "user", "content": "ID MBR100000078 NPI 1234567893"}], REDACTOR)
    sent = client.all_text()
    assert "Tanaka" not in sent and "MBR100000078" not in sent and "1234567893" not in sent
    assert llm.records[0].messages[1]["content"] == f"ID {MEMBER_ID} NPI {PROVIDER_NPI}"


def test_full_pipeline_sends_no_identifier(monkeypatch):
    """Identifiers planted in a passage and in the facts never reach the model in any call."""
    ret = cigna_knee_retrieval()
    ret.tasks[0].kept[0].text += " Reviewed for Will Tanaka, member MBR100000078, NPI 1234567893."
    llm, client = fake_llm(
        necessity_reply(value(3, "months", "at least three (3) months' duration"), "not_required"),
        {"explanation": "Criteria met [S1].", "recommended_actions": []},
        {"letter": "Dear Cigna, re {{PATIENT_NAME}} ({{MEMBER_ID}}), rendering NPI {{PROVIDER_NPI}}. " * 2,
         "cited_source_ids": ["S1"]})
    out = extract_rules(llm, cigna_knee_request(), ret, REDACTOR)
    facts = knee_facts(14, 2)
    verdict = medical_necessity.decide(facts, out.rules)
    explain(llm, verdict=verdict, facts=facts, extraction=out, stats_sentence="4 of 8 similar denials (50%) were later paid after appeal.", retrieval=ret,
            request=cigna_knee_request(), redactor=REDACTOR)
    letter = draft_appeal(llm, row=ROW, verdict=verdict, facts=facts, extraction=out, retrieval=ret,
                          request=cigna_knee_request(), redactor=REDACTOR)
    sent = client.all_text()
    assert client.calls == 3
    for secret in ("Tanaka", "MBR100000078", "1234567893", "1987654321"):
        assert secret not in sent
    assert "Will Tanaka (MBR100000078), rendering NPI 1234567893" in letter.text    # filled back in code


# ── JSON validation: retry once, then give up ──────────────────────────

def test_invalid_reply_is_retried_once_with_the_error():
    llm, client = fake_llm("not json", necessity_reply(None, "not_found"))
    out = extract_rules(llm, cigna_knee_request(), cigna_knee_retrieval(), REDACTOR)
    assert out.status == "ok" and client.calls == 2 and len(out.errors) == 1
    assert "not valid" in client.requests[1]["messages"][-1]["content"]


def test_two_invalid_replies_fall_back_to_review():
    bad = {"min_conservative": None, "formal_pt_status": "stated", "min_formal_pt": None}   # stated without value
    llm, client = fake_llm(bad, "```json\n{oops}\n```")
    out = extract_rules(llm, cigna_knee_request(), cigna_knee_retrieval(), REDACTOR)
    assert out.status == "invalid_output" and client.calls == 2 and len(out.errors) == 2
    assert medical_necessity.decide(knee_facts(20, 20), out.rules).verdict == Verdict.NEEDS_HUMAN_REVIEW


def test_filing_invalid_twice_is_review():
    llm, _ = fake_llm("{}", '{"filing_limit": {"value": "ninety"}}')
    out = extract_rules(llm, filing_retrieval(Payer.CIGNA).request, filing_retrieval(Payer.CIGNA), REDACTOR)
    assert out.status == "invalid_output" and out.rules.filing_limit_days is None
    facts = TimelyFilingFacts(None, None, 120, None)
    assert timely_filing.decide(facts, out.rules).verdict == Verdict.NEEDS_HUMAN_REVIEW


def test_llm_unreachable_is_review():
    llm, _ = fake_llm(LLMError("LLM unavailable after 6 attempts: RateLimitError"))
    out = extract_rules(llm, cigna_knee_request(), cigna_knee_retrieval(), REDACTOR)
    assert out.status == "llm_error"
    assert medical_necessity.decide(knee_facts(20, 20), out.rules).verdict == Verdict.NEEDS_HUMAN_REVIEW


def test_ask_json_extra_validation_counts_as_failure():
    from pydantic import BaseModel

    class M(BaseModel):
        code: str

    def only_29(m):
        if m.code != "29":
            raise ValueError("must be 29")

    llm, client = fake_llm({"code": "18"}, {"code": "29"})
    obj, errors = ask_json(llm, "t", [{"role": "user", "content": "x"}], REDACTOR, M, validate=only_29)
    assert obj.code == "29" and "must be 29" in errors[0]


# ── units: the model reports, code converts ────────────────────────────

@pytest.mark.parametrize("v, unit, weeks", [(12, "weeks", 12), (3, "months", 13), (6, "months", 26),
                                            (90, "days", 13), (1, "years", 52)])
def test_to_weeks(v, unit, weeks):
    assert to_weeks(v, unit) == weeks


@pytest.mark.parametrize("v, unit, days", [(90, "days", 90), (12, "months", 365), (1, "years", 365),
                                           (6, "months", 183), (2, "weeks", 14)])
def test_to_days(v, unit, days):
    assert to_days(v, unit) == days


def test_cigna_three_months_becomes_13_weeks():
    llm, client = fake_llm(necessity_reply(value(3, "months", "for at least three (3) months' duration"),
                                           "not_required"))
    out = extract_rules(llm, cigna_knee_request(), cigna_knee_retrieval(), REDACTOR)
    assert out.rules.min_weeks == 13 and out.rules.min_formal_pt_weeks is None and out.rules.pt_rule_known
    assert out.values[0].reason == "3 months = 13 weeks"
    assert client.requests[0]["temperature"] == 0


def test_medicare_twelve_months_becomes_365_days():
    ret = filing_retrieval(Payer.MEDICARE)
    llm, _ = fake_llm({"filing_limit": value(12, "months", "no later than 12 months, or 1 calendar year, after"),
                       "notes": "ch. 1 §70"})
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.rules.filing_limit_days == 365
    assert "Medicare Claims Processing Manual, S1" == out.rules.source


def test_aetna_half_of_conservative_therapy_becomes_6_weeks():
    llm, _ = fake_llm(necessity_reply(
        value(12, "weeks", "should have at least 12 weeks of non-surgical treatment documented"), "stated",
        value(0.5, "fraction_of_conservative", "with at least half of the necessary conservative therapy "
                                               "consisting of formal physical therapy")))
    ret = aetna_knee_retrieval()
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert (out.rules.min_weeks, out.rules.min_formal_pt_weeks, out.rules.pt_rule_known) == (12, 6, True)
    assert out.values[1].reason == "0.5 of 12 weeks = 6 weeks (rounded up)"


def test_the_gap_patient_fails_aetna_and_passes_cigna():
    """Same history (14 weeks of care, 2 weeks formal PT): Aetna's PT rule fails it, Cigna's has none."""
    facts = knee_facts(14, 2)
    llm, _ = fake_llm(necessity_reply(
        value(12, "weeks", "at least 12 weeks of non-surgical treatment"), "stated",
        value(0.5, "fraction_of_conservative", "at least half of the necessary conservative therapy")))
    aetna = extract_rules(llm, aetna_knee_retrieval().request, aetna_knee_retrieval(), REDACTOR)
    llm, _ = fake_llm(necessity_reply(value(3, "months", "at least three (3) months' duration"), "not_required"))
    cigna = extract_rules(llm, cigna_knee_request(), cigna_knee_retrieval(), REDACTOR)
    assert medical_necessity.decide(facts, aetna.rules).verdict == Verdict.VALID_DENIAL
    assert medical_necessity.decide(facts, cigna.rules).verdict == Verdict.PROBABLE_PAYER_ERROR


# ── the three formal-PT states ──────────────────────────────────────────

def test_pt_not_found_is_review_even_with_a_duration():
    llm, _ = fake_llm(necessity_reply(value(12, "weeks", "at least 12 weeks of non-surgical treatment"), "not_found"))
    out = extract_rules(llm, aetna_knee_retrieval().request, aetna_knee_retrieval(), REDACTOR)
    assert out.rules.min_weeks == 12 and not out.rules.pt_rule_known
    result = medical_necessity.decide(knee_facts(20, 0), out.rules)
    assert result.verdict == Verdict.NEEDS_HUMAN_REVIEW and "physical therapy" in result.reason


def test_pt_not_required_without_a_verified_duration_is_not_trusted():
    llm, _ = fake_llm(necessity_reply(value(3, "months", "a sentence that is not in the passage"), "not_required"))
    out = extract_rules(llm, cigna_knee_request(), cigna_knee_retrieval(), REDACTOR)
    assert out.rules.min_weeks is None and not out.rules.pt_rule_known
    assert medical_necessity.decide(knee_facts(20, 0), out.rules).verdict == Verdict.NEEDS_HUMAN_REVIEW


def test_pt_stated_but_unverified_is_review_not_a_silent_pass():
    """A PT rule the model saw but could not prove must not let the claim pass on weeks alone."""
    llm, _ = fake_llm(necessity_reply(
        value(12, "weeks", "at least 12 weeks of non-surgical treatment"), "stated",
        value(6, "weeks", "at least 6 weeks of formal physical therapy")))          # invented quote
    out = extract_rules(llm, aetna_knee_retrieval().request, aetna_knee_retrieval(), REDACTOR)
    assert out.values[1].accepted is False and "quote not found" in out.values[1].reason
    assert out.rules.min_formal_pt_weeks is None and not out.rules.pt_rule_known
    assert medical_necessity.decide(knee_facts(20, 0), out.rules).verdict == Verdict.NEEDS_HUMAN_REVIEW


# ── quote / source verification ─────────────────────────────────────────

def test_quote_not_found_makes_the_value_null():
    ret = filing_retrieval(Payer.CIGNA)
    llm, _ = fake_llm({"filing_limit": value(90, "days", "claims must be received within 90 days"), "notes": ""})
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.rules.filing_limit_days is None and out.values[0].reason == "quote not found in S1"


def test_uncited_value_is_null():
    ret = filing_retrieval(Payer.CIGNA)
    llm, _ = fake_llm({"filing_limit": value(90, "days", "90 days after the date of service", sid="S7"), "notes": ""})
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.rules.filing_limit_days is None and "not one of the passages" in out.values[0].reason


def test_missing_source_id_fails_validation():
    ret = filing_retrieval(Payer.CIGNA)
    no_source = {"filing_limit": {"value": 90, "unit": "days", "quote": "90 days after the date of service"}}
    llm, client = fake_llm(no_source, no_source)
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.status == "invalid_output" and client.calls == 2 and out.rules.filing_limit_days is None


def test_quote_must_contain_the_value():
    ret = filing_retrieval(Payer.CIGNA)
    llm, _ = fake_llm({"filing_limit": value(60, "days", "A participating health care provider | 90 days after the"),
                       "notes": ""})
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.rules.filing_limit_days is None and "does not contain the value 60" in out.values[0].reason


def test_quote_matching_ignores_whitespace_case_and_typographic_quotes():
    assert quote_in_chunk("failure of provider-directed  non-surgical management for at least three (3) months'",
                          CIGNA_TOTAL_KNEE.replace("'", "’"))
    assert not quote_in_chunk("three (3) months", "nothing")
    assert not quote_in_chunk("(3)", CIGNA_TOTAL_KNEE)                                   # too short to mean anything
    assert value_in_quote(3, "three (3) months") and value_in_quote(0.5, "at least half of")
    assert not value_in_quote(6, "at least half of the 12 weeks")


# ── procedure match ─────────────────────────────────────────────────────


# Quotes shortened with "..." (stage 5 review): each piece verbatim, in order, >= MIN_QUOTE_WORDS words,
# and the number inside one piece. Text from the CMS chapter 1 wording (CMS_FILING).
def test_gapped_quote_is_accepted():
    quote = "Claims must be filed ... no later than 12 months, or 1 calendar year"
    assert quote_in_chunk(quote, CMS_FILING) and value_in_quote(12, quote)
    assert quote_in_chunk("Claims must be filed … no later than 12 months", CMS_FILING)   # the "…" character too


def test_gapped_quote_with_pieces_out_of_order_is_rejected():
    assert not quote_in_chunk("no later than 12 months ... Claims must be filed", CMS_FILING)


def test_gapped_quote_with_a_too_short_piece_is_rejected():
    assert not quote_in_chunk("Claims must be filed ... 12 months", CMS_FILING)           # "12 months" is 2 words


def test_value_must_sit_inside_one_piece():
    assert not value_in_quote(12, "Claims must be filed ... with the appropriate Medicare")     # no piece has it

def test_partial_knee_section_is_ignored_for_a_total_knee_claim():
    llm, client = fake_llm(necessity_reply(value(3, "months", "for at least three (3) months' duration", sid="S2"),
                                           "not_required"))
    out = extract_rules(llm, cigna_knee_request("27447"), cigna_knee_retrieval("27447"), REDACTOR)
    assert out.rules.min_weeks is None and not out.rules.pt_rule_known
    assert "different procedure ('partial knee')" in out.values[0].reason
    prompt = client.requests[0]["messages"][1]["content"]
    assert "CPT 27447, total knee replacement (knee arthroplasty)" in prompt and "Ignore those" in prompt


def test_same_quote_from_the_matching_section_is_accepted():
    llm, _ = fake_llm(necessity_reply(value(3, "months", "for at least three (3) months' duration", sid="S1"),
                                      "not_required"))
    out = extract_rules(llm, cigna_knee_request("27447"), cigna_knee_retrieval("27447"), REDACTOR)
    assert out.rules.min_weeks == 13


def test_partial_knee_claim_uses_the_partial_section():
    assert other_procedure_in_section("27446", "Partial Knee Replacement > Partial Knee Replacement Indications") is None
    assert other_procedure_in_section("27446", "Total Knee Replacement > Total Knee Replacement Indications") == \
        "total knee"
    assert other_procedure_in_section("27447", "Policy > Medical Necessity") is None     # mixed section: prompt's job
    assert other_procedure_in_section("72148", "Neck (Cervical Spine) Pain (SP-3) > x") == "cervical"


def test_criteria_must_come_from_a_coverage_policy_not_a_manual():
    llm, _ = fake_llm(necessity_reply(value(180, "days", "within 180 days of the date of the initial", sid="S3"),
                                      "not_required"))
    out = extract_rules(llm, cigna_knee_request(), cigna_knee_retrieval(), REDACTOR)
    assert out.rules.min_weeks is None and "not one of the passages" in out.values[0].reason


# ── timely filing: participating limit ──────────────────────────────────

def test_cigna_participating_90_days():
    ret = filing_retrieval(Payer.CIGNA)
    llm, client = fake_llm({"filing_limit": value(90, "days", "A participating health care provider | 90 days after "
                                                             "the date of service"), "notes": "filing page"})
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.rules.filing_limit_days == 90
    assert "The provider is participating (in-network) with Cigna" in client.requests[0]["messages"][1]["content"]
    facts = TimelyFilingFacts(date(2026, 1, 1), date(2026, 5, 1), 120, None)
    result = timely_filing.decide(facts, out.rules)
    assert result.verdict == Verdict.VALID_DENIAL and "limit 90 days" in result.reason


def test_non_participating_limit_is_rejected():
    ret = filing_retrieval(Payer.CIGNA)
    llm, _ = fake_llm({"filing_limit": value(180, "days", "A non-participating health care provider | 180 days "
                                                          "after the date of service"), "notes": ""})
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.rules.filing_limit_days is None and "non-participating" in out.values[0].reason


# ── when no call is made ────────────────────────────────────────────────

def test_categories_without_thresholds_make_no_call():
    llm, client = fake_llm()
    req = RetrievalRequest(category=DenialCategory.PRIOR_AUTH, payer=Payer.AETNA, cpt="27447", carc="197")
    out = extract_rules(llm, req, filing_retrieval(Payer.CIGNA), REDACTOR)
    assert out.status == "not_needed" and client.calls == 0


def test_no_coverage_passages_means_no_call_and_review():
    ret = cigna_knee_retrieval()
    ret.tasks[0].kept = []
    llm, client = fake_llm()
    out = extract_rules(llm, ret.request, ret, REDACTOR)
    assert out.status == "no_passages" and client.calls == 0 and not out.rules.coverage_found
    assert medical_necessity.decide(knee_facts(20, 20), out.rules).verdict == Verdict.NEEDS_HUMAN_REVIEW


# ── Stage 2: explanation ────────────────────────────────────────────────

def _payer_error() -> VerdictResult:
    return VerdictResult(DenialCategory.MEDICAL_NECESSITY, Verdict.PROBABLE_PAYER_ERROR,
                         "14 weeks of conservative care, 2 weeks of formal PT; policy requires at least 13 weeks",
                         ("Appeal with the treatment history and the policy criteria.",))


def _outcome() -> ExtractionOutcome:
    from app.checks.types import ExtractedRules
    return ExtractionOutcome(ExtractedRules(coverage_found=True, min_weeks=13), "ok", pt_status="not_required")


def test_explanation_strips_invalid_citations_and_keeps_code_actions_first():
    ret = cigna_knee_retrieval()
    llm, client = fake_llm({"explanation": "Cigna requires three months [S1] and the code says [C1]. See [S9]. "
                                           "Recovery is 87% likely.",
                            "recommended_actions": ["Attach PT notes [S2].", "Ask about [S8]."]})
    out = explain(llm, verdict=_payer_error(), facts=knee_facts(14, 2), extraction=_outcome(),
                  stats_sentence="4 of 8 similar denials (50%) were later paid after appeal.", retrieval=ret, request=cigna_knee_request(),
                  redactor=REDACTOR)
    assert out.status == "ok"
    assert "[S1]" in out.text and "[C1]" in out.text and "[S9]" not in out.text and "See." in out.text
    assert sorted(out.removed_citations) == ["S8", "S9"]
    assert out.actions == ["Appeal with the treatment history and the policy criteria.", "Attach PT notes [S2].",
                           "Ask about."]
    assert out.unsupported_numbers == ["87"]                       # a number the model made up is flagged
    prompt = client.requests[0]["messages"][1]["content"]
    assert "Verdict (decided by code): probable_payer_error" in prompt
    assert "4 of 8 similar denials (50%) were later paid after appeal." in prompt          # the code's sentence
    assert "- 1 week above the minimum conservative care" in prompt                     # 14 against 13, by code
    assert "[C1] CARC 50:" in prompt


def test_differences_are_computed_by_code_only_when_the_check_ran():
    from app.checks.types import ExtractedRules, PriorAuthFacts, TimelyFilingFacts
    from app.llm.explanation import computed_differences

    def late(days):
        return TimelyFilingFacts(service_from=date(2025, 1, 1), received_date=None, days_to_file=days, delay_reason=None)

    assert computed_differences(late(400), ExtractedRules(filing_limit_days=365)) == ["filed 35 days after the filing limit"]
    assert computed_differences(late(60), ExtractedRules(filing_limit_days=90)) == [
        "filed 30 days before the filing limit ran out"]
    assert computed_differences(late(400), ExtractedRules()) == []                         # limit not stated
    rules = ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6)
    assert computed_differences(knee_facts(16, 0), rules) == [
        "4 weeks above the minimum conservative care", "6 weeks short of the minimum formal physical therapy"]
    assert computed_differences(knee_facts(13, 5), ExtractedRules(coverage_found=True, min_weeks=13)) == [
        "exactly the minimum conservative care"]                                            # no PT minimum given
    assert computed_differences(PriorAuthFacts(auth_number=None), rules) == []            # other checks: none
    assert computed_differences(late(400), None) == []


def test_explanation_falls_back_when_the_reply_is_invalid_twice():
    llm, _ = fake_llm('{"explanation": ""}', "nope")
    out = explain(llm, verdict=_payer_error(), facts=knee_facts(14, 2), extraction=_outcome(), stats_sentence=None,
                  retrieval=cigna_knee_retrieval(), request=cigna_knee_request(), redactor=REDACTOR)
    assert out.status == "fallback" and "probable_payer_error" in out.text
    assert out.actions == list(_payer_error().actions)


def test_strip_invalid_citations_helper():
    text, removed = strip_invalid_citations("A [S1] b [S4], c [C2].", {"S1", "C2"})
    assert text == "A [S1] b, c [C2]." and removed == ["S4"]



def test_full_width_citations_are_validated_and_normalised():
    # gpt-oss sometimes writes 【S1】 (live run 2, UHC letter).
    text, removed = strip_invalid_citations("A 【S1】 b 【S9】, c (see [S4]).", {"S1"})
    assert text == "A [S1] b, c." and removed == ["S9", "S4"]

# ── appeal letter ───────────────────────────────────────────────────────

def test_no_letter_for_valid_denial_and_review_only_on_request():
    valid = VerdictResult(DenialCategory.MEDICAL_NECESSITY, Verdict.VALID_DENIAL, "r")
    review = VerdictResult(DenialCategory.MEDICAL_NECESSITY, Verdict.NEEDS_HUMAN_REVIEW, "r")
    llm, client = fake_llm()
    kw = dict(row=ROW, facts=knee_facts(1, 0), extraction=_outcome(), retrieval=cigna_knee_retrieval(),
              request=cigna_knee_request(), redactor=REDACTOR)
    with pytest.raises(AppealNotAllowed):
        draft_appeal(llm, verdict=valid, **kw)
    with pytest.raises(AppealNotAllowed):
        draft_appeal(llm, verdict=review, **kw)
    assert client.calls == 0
    llm, _ = fake_llm({"letter": "Dear Cigna, please reconsider claim SYN-26-000001 for {{PATIENT_NAME}}. " * 2,
                       "cited_source_ids": ["S1"]})
    letter = draft_appeal(llm, verdict=review, on_request=True, **kw)
    assert letter.verify_before_sending and letter.text.startswith(VERIFY_BANNER) and "Will Tanaka" in letter.text


def test_letter_must_cite_a_given_passage_and_loses_s_markers():
    llm, client = fake_llm({"letter": "Dear Cigna, per your policy [S1], " * 3, "cited_source_ids": ["S7"]},
                           {"letter": "Dear Cigna, per CMM-311 Total Knee Replacement Indications [S1], " * 2,
                            "cited_source_ids": ["S1", "S7"]})
    letter = draft_appeal(llm, row=ROW, verdict=_payer_error(), facts=knee_facts(14, 2), extraction=_outcome(),
                          retrieval=cigna_knee_retrieval(), request=cigna_knee_request(), redactor=REDACTOR)
    assert client.calls == 2 and "cited_source_ids must include" in letter.errors[0]
    assert letter.cited_source_ids == ["S1"] and "[S1]" not in letter.text and not letter.verify_before_sending


def test_letter_claiming_enclosures_is_retried():
    # Live run 1: "Enclosed are the medical records ..." - the model cannot know what will be sent.
    llm, client = fake_llm({"letter": "Dear Cigna, per CMM-311. Enclosed are the medical records. " * 2,
                            "cited_source_ids": ["S1"]},
                           {"letter": "Dear Cigna, per CMM-311 Total Knee Replacement Indications. [ENCLOSURES] " * 2,
                            "cited_source_ids": ["S1"]})
    letter = draft_appeal(llm, row=ROW, verdict=_payer_error(), facts=knee_facts(14, 2), extraction=_outcome(),
                          retrieval=cigna_knee_retrieval(), request=cigna_knee_request(), redactor=REDACTOR)
    assert client.calls == 2 and 'says "Enclosed"' in letter.errors[0]
    assert "[ENCLOSURES]" in letter.text and "nclosed" not in letter.text


def test_passage_ids_in_letters_are_removed_or_sent_back():
    # Live run 2: "(see S2)" and 【S1】; live run 3: the model repeated "(see S1)" on the retry -> code removes it.
    llm, client = fake_llm({"letter": "Dear Cigna, per CMM-311 (see S1), criteria met (S1, S3) 【S1】. As S1 says, pay. " * 2,
                            "cited_source_ids": ["S1"]},
                           {"letter": "Dear Cigna, per CMM-311 (see S1), the criteria are met [S1] 【S1】. " * 2,
                            "cited_source_ids": ["S1"]})
    letter = draft_appeal(llm, row=ROW, verdict=_payer_error(), facts=knee_facts(14, 2), extraction=_outcome(),
                          retrieval=cigna_knee_retrieval(), request=cigna_knee_request(), redactor=REDACTOR)
    assert client.calls == 2 and 'passage id "S1"' in letter.errors[0]       # "As S1 says" is sent back
    assert "S1" not in letter.text and "per CMM-311, the criteria are met." in letter.text


def test_letter_without_passages_is_told_not_to_refer_to_any_policy():
    # Live run 1: with no passages, the duplicate letter invented "Aetna's policy that a duplicate denial requires ...".
    request = RetrievalRequest(category=DenialCategory.DUPLICATE, payer=Payer.AETNA, cpt="83036", carc="18")
    ret = retrieval(request, (DocType.PAYER_MANUAL, QueryTemplate.DUPLICATE, []))      # nothing passed
    verdict = VerdictResult(DenialCategory.DUPLICATE, Verdict.PROBABLE_PAYER_ERROR, "no earlier claim found")
    llm, client = fake_llm({"letter": "Dear Aetna, no earlier claim matches this one. Please reconsider. " * 2,
                            "cited_source_ids": []})
    letter = draft_appeal(llm, row=ROW, verdict=verdict, facts=DuplicateFacts("1", (), None, None), extraction=_outcome(), retrieval=ret,
                          request=ret.request, redactor=REDACTOR)
    prompt = client.requests[0]["messages"][1]["content"]
    assert "Do not describe, quote or refer to any payer policy" in prompt
    assert "could NOT confirm" not in prompt and letter is not None


def test_review_letter_is_told_not_to_claim_the_criteria_are_met():
    # Live run 1: the UHC review letter argued the policy "does not include any requirement".
    review = VerdictResult(DenialCategory.MEDICAL_NECESSITY, Verdict.NEEDS_HUMAN_REVIEW, "criteria not found")
    llm, client = fake_llm({"letter": "Dear Cigna, please tell us which criteria you applied. " * 2,
                            "cited_source_ids": ["S1"]})
    draft_appeal(llm, row=ROW, verdict=review, facts=knee_facts(1, 0), extraction=_outcome(),
                 retrieval=cigna_knee_retrieval(), request=cigna_knee_request(), redactor=REDACTOR, on_request=True)
    prompt = client.requests[0]["messages"][1]["content"]
    assert "could NOT confirm" in prompt and "ask the payer to identify the specific criteria" in prompt
    assert "Do not describe, quote or refer" not in prompt


def test_medicare_letter_is_a_request_for_redetermination():
    ret = filing_retrieval(Payer.MEDICARE)
    verdict = VerdictResult(DenialCategory.TIMELY_FILING, Verdict.PROBABLE_PAYER_ERROR, "filed 200 days after service")
    llm, client = fake_llm({"letter": "Request for redetermination for {{MEMBER_ID}} ..." * 3, "cited_source_ids": ["S1"]})
    letter = draft_appeal(llm, row=ROW, verdict=verdict, facts=TimelyFilingFacts(None, None, 200, None),
                          extraction=_outcome(), retrieval=ret, request=ret.request, redactor=REDACTOR)
    assert "request for redetermination" in client.requests[0]["messages"][1]["content"]
    assert letter.kind.startswith("a request for redetermination") and "MBR100000078" in letter.text


# ── free-text denial reason ─────────────────────────────────────────────

CANDIDATES = [("197", "CARC 197: Precertification/authorization/notification/pre-treatment absent.", 0.2),
              ("15", "CARC 15: The authorization number is missing, invalid, or does not apply.", 0.3),
              ("29", "CARC 29: The time limit for filing has expired.", 0.5)]


def test_free_text_picks_a_candidate():
    llm, client = fake_llm({"code": "197", "reason": "no authorization obtained"})
    out = map_free_text(llm, "Service was not authorized before it was rendered", CANDIDATES)
    assert out.code == "197" and out.category == DenialCategory.PRIOR_AUTH and out.status == "ok"
    assert client.requests[0]["temperature"] == 0


def test_free_text_code_outside_the_candidates_is_rejected():
    llm, client = fake_llm({"code": "50", "reason": ""}, {"code": "999", "reason": ""})
    out = map_free_text(llm, "not medically necessary", CANDIDATES)
    assert client.calls == 2 and out.code is None and out.category == DenialCategory.OTHER
    assert out.status == "invalid_output"


def test_free_text_none_is_other():
    llm, _ = fake_llm({"code": "none", "reason": "no candidate fits"})
    out = map_free_text(llm, "something else entirely", CANDIDATES)
    assert out.code is None and out.category == DenialCategory.OTHER and out.status == "ok"
