"""
Stage 5: the analysis pipeline through the API, offline.

The app runs with a fake retriever (a few corpus-like passages per case), a
prompt-aware fake LLM client (valid replies for each prompt kind) and the
temporary seeded database from conftest.py. One test per verdict's main
path, plus the endpoints around it. The real models and the real LLM are
exercised by scripts/eval_pipeline.py (logs/stage-5-eval.txt).
"""

from __future__ import annotations

import json
import re
from typing import List

import pytest
from fastapi.testclient import TestClient

from app.analysis.pipeline import Services
from app.api.main import create_app
from app.core.enums import DenialCategory, DocType, Payer
from app.core.routing import QueryTemplate
from app.db.session import make_engine, make_session_factory
from app.llm import prompts
from app.llm.appeal import VERIFY_BANNER
from app.llm.client import LLMResponse
from app.retrieval.search import RetrievalRequest, RetrievalResult
from tests.llm_fixtures import APPEAL_MANUAL, CIGNA_TOTAL_KNEE, CMS_FILING, passage, retrieval, value


class FakeRetriever:
    """Corpus-like passages for the cases the tests use; nothing for the rest."""

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        if request.category == DenialCategory.MEDICAL_NECESSITY and request.payer == Payer.CIGNA:
            return retrieval(request,
                             (DocType.COVERAGE_POLICY, QueryTemplate.NECESSITY_CRITERIA, [
                                 passage("S1", CIGNA_TOTAL_KNEE, payer="CIGNA", doc_type=DocType.COVERAGE_POLICY,
                                         section="Total Knee Replacement > Total Knee Replacement Indications",
                                         title="Cigna CMM-311: Knee Replacement/Arthroplasty")]),
                             (DocType.PAYER_MANUAL, QueryTemplate.APPEAL, [
                                 passage("S2", APPEAL_MANUAL, payer="CIGNA", doc_type=DocType.PAYER_MANUAL,
                                         section="How to Submit an Appeal", title="Cigna: Appeals")]))
        if request.category == DenialCategory.TIMELY_FILING and request.payer == Payer.MEDICARE:
            return retrieval(request, (DocType.CMS_MANUAL, QueryTemplate.FILING, [
                passage("S1", CMS_FILING, payer="MEDICARE", doc_type=DocType.CMS_MANUAL,
                        section="Chapter 1 > 70 - Time Limitations", title="Medicare Claims Processing Manual")]))
        return retrieval(request, (DocType.PAYER_MANUAL, QueryTemplate.APPEAL, []))

    def search_codes(self, text: str, k: int = 5):
        return [("197", "CARC 197: Precertification/authorization/notification/pre-treatment absent.", 0.03),
                ("15", "CARC 15: The authorization number is missing, invalid, or does not apply.", 0.02)][:k]


class PromptAwareClient:
    """A valid reply for each prompt kind, like a well-behaved model. Records the prompts it gets."""

    def __init__(self) -> None:
        self.requests: List[list] = []

    def complete(self, messages, *, temperature, json_mode) -> LLMResponse:
        self.requests.append(messages)
        system, user = messages[0]["content"], messages[1]["content"]
        if system == prompts.EXTRACTION_SYSTEM and "timely filing limit" in user:
            reply = {"filing_limit": value(12, "months", "no later than 12 months, or 1 calendar year"),
                     "notes": "Chapter 1 section 70."}
        elif system == prompts.EXTRACTION_SYSTEM:
            reply = {"min_conservative": value(3, "months", "for at least three (3) months' duration"),
                     "formal_pt_status": "not_required", "min_formal_pt": None,
                     "matched_section": "Total Knee Replacement Indications", "criteria_summary": "3 months."}
        elif system == prompts.EXPLANATION_SYSTEM:
            reply = {"explanation": "The verdict follows from the claim facts [C1].", "recommended_actions": []}
        elif system == prompts.APPEAL_SYSTEM:
            cited = sorted(set(re.findall(r"\[(S\d+)\]", user)))[:1]
            reply = {"letter": "Dear Appeals Reviewer, we ask you to reconsider the claim for {{PATIENT_NAME}}, "
                               "member {{MEMBER_ID}}. [ENCLOSURES] [SIGNATURE]", "cited_source_ids": cited}
        elif system == prompts.BATCH_SUMMARY_SYSTEM:
            reply = {"summary": "Start with the top cluster."}
        elif system == prompts.FREE_TEXT_SYSTEM:
            reply = {"code": re.search(r"^- (\w+):", user, re.M).group(1), "reason": "first candidate"}
        else:
            raise AssertionError("unexpected prompt")
        return LLMResponse(text=json.dumps(reply), model="fake", prompt_tokens=100, completion_tokens=20,
                           latency_s=0.0)


@pytest.fixture(scope="module")
def api(seeded_db_url):
    client = PromptAwareClient()
    engine = make_engine(seeded_db_url)
    app = create_app(services=Services(FakeRetriever(), client), session_factory=make_session_factory(engine))
    with TestClient(app) as http:
        http.llm = client
        yield http


def analyse(api, claim_id):
    r = api.post("/analysis/claim", json={"claim_id": claim_id})
    assert r.status_code == 200, r.text
    return r.json()


# ── one main path per verdict ───────────────────────────────────────────

def test_valid_denial_missing_field_no_extraction_no_letter(api):
    out = analyse(api, "SYN-26-000019")                       # example "missing_field"
    assert out["category"] == "missing_information" and out["verdict"]["verdict"] == "valid_denial"
    assert out["rules"]["status"] == "not_needed"
    assert out["appeal_letter"]["generated"] is False
    assert out["usage"]["llm_calls"] == 1                     # the explanation only
    assert out["sources"][0]["id"] == "C1" and out["statistics"]["label"]


def test_probable_payer_error_auth_on_claim_gets_a_letter_with_identifiers_restored(api):
    out = analyse(api, "SYN-26-000276")                       # example "auth_on_claim_denied"
    assert out["verdict"]["verdict"] == "probable_payer_error"
    letter = out["appeal_letter"]
    assert letter["generated"] and not letter["verify_before_sending"]
    assert "{{" not in letter["text"] and out["claim"]["subscriber_id"] in letter["text"]
    assert out["usage"]["llm_calls"] == 2                     # explanation + letter


def test_needs_human_review_plan_exclusion_letter_only_on_request(api):
    out = analyse(api, "SYN-26-000116")                       # example "plan_exclusion"
    assert out["verdict"]["verdict"] == "needs_human_review" and out["appeal_letter"]["generated"] is False
    r = api.post("/analysis/appeal-letter", json={"claim": {"claim_id": "SYN-26-000116"}})
    assert r.status_code == 200
    letter = r.json()["appeal_letter"]
    assert letter["generated"] and letter["verify_before_sending"] and letter["text"].startswith(VERIFY_BANNER)


def test_llm_path_cigna_gap_build_is_probable_payer_error(api):
    r = api.post("/analysis/build", json={"patient_id": "MBR100000078", "payer": "CIGNA", "cpt": "27447",
                                          "carc": "50"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["rules"]["status"] == "ok" and out["rules"]["applied"]["min_weeks"] == 13
    assert out["verdict"]["verdict"] == "probable_payer_error"
    assert {s["id"] for s in out["sources"]} >= {"C1", "S1", "S2"}
    assert out["build_notes"] and out["appeal_letter"]["cited_source_ids"] == ["S1"]


def test_llm_path_medicare_late_filing_is_valid_denial(api):
    out = analyse(api, "SYN-26-000072")                       # example "medicare_late_filing"
    assert out["rules"]["applied"]["filing_limit_days"] == 365
    assert out["verdict"]["verdict"] == "valid_denial" and out["verdict"]["caveats"]


def test_raw_835_837_gives_the_same_verdict_as_the_stored_claim(api):
    stored = api.get("/claims/SYN-26-000276").json()
    r = api.post("/analysis/claim", json={"edi_835": stored["raw_835"], "edi_837": stored["raw_837"]})
    assert r.status_code == 200 and r.json()["verdict"]["verdict"] == "probable_payer_error"


def test_free_text_maps_to_a_candidate_then_analyses(api):
    r = api.post("/analysis/free-text", json={"payer": "Aetna", "cpt": "27447",
                                              "text": "Services were rendered without prior authorization."})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["mapping"]["code"] == "197" and out["mapping"]["category"] == "prior_auth"
    assert out["analysis"]["category"] == "prior_auth"


def test_no_identifier_reaches_the_llm(api):
    sent = "\n".join(m["content"] for req in api.llm.requests for m in req)
    stored = api.get("/claims/SYN-26-000276").json()
    for ident in (stored["subscriber_id"], stored["rendering_npi"], stored["patient_last"]):
        assert ident not in sent


# ── the other endpoints ─────────────────────────────────────────────────

def test_health_patients_claims_stats_examples(api):
    assert api.get("/health").json() == {"status": "ok", "database": "ok", "llm": "configured"}
    patients = {p["patient_id"]: p for p in api.get("/patients").json()}
    assert len(patients) == 400 and patients["MBR100000078"]["payer"] == "CIGNA"
    assert "knee_replacement" in patients["MBR100000078"]["history"]
    claims = api.get("/claims", params={"payer": "CIGNA", "carc": "29", "denied": True, "limit": 5}).json()
    assert 0 < len(claims) <= 5 and all(c["payer"] == "CIGNA" and c["carc"] == "29" for c in claims)
    assert "raw_835" not in claims[0]
    assert api.get("/claims/NOPE").status_code == 404
    stats = api.get("/stats/recovery", params={"payer": "Cigna", "carc": "29"}).json()
    assert stats["finished"] >= 8 and "of" in stats["label"]
    examples = api.get("/examples").json()
    assert len(examples) == 10 and all("expected_verdict" not in e for e in examples)


def test_bad_inputs(api):
    assert api.post("/analysis/claim", json={}).status_code == 422
    assert api.post("/analysis/build", json={"patient_id": "MBR100000078", "payer": "Aetna", "cpt": "27447",
                                             "carc": "50"}).status_code == 422          # not the patient's payer
    assert api.post("/batch/triage", json={"sample": 10, "claim_ids": ["SYN-26-000019"]}).status_code == 422
    assert api.post("/batch/triage", json={"claim_ids": ["SYN-26-000019", "NOPE"]}).status_code == 404


# ── batch triage ────────────────────────────────────────────────────────

def test_batch_triage_sample_ranked_with_one_llm_call(api):
    r = api.post("/batch/triage", json={"sample": 60})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["n_claims"] == 60 and sum(c["count"] for c in out["clusters"]) == 60
    assert [e["k"] for e in out["elbow"]] == list(range(2, 11)) and 2 <= out["k"] <= 10
    recoveries = [c["expected_recovery"] for c in out["clusters"]]
    assert recoveries == sorted(recoveries, reverse=True) and [c["rank"] for c in out["clusters"]][0] == 1
    assert out["expected_recovery"] == pytest.approx(sum(recoveries), abs=0.05)
    assert out["summary"]["status"] == "ok" and out["usage"]["llm_calls"] == 1     # one call per batch
    for c in out["clusters"]:                                                        # payer detail per cluster
        breakdown = c["payer_breakdown"]
        assert sum(p["count"] for p in breakdown) == c["count"]
        assert [p["count"] for p in breakdown] == sorted((p["count"] for p in breakdown), reverse=True)
        assert sum(p["expected_recovery"] for p in breakdown) == pytest.approx(c["expected_recovery"], abs=0.05)
    assert api.post("/batch/triage", json={"sample": 60}).json()["clusters"] == out["clusters"]   # fixed seed


def test_batch_triage_by_ids_skips_paid_claims(api):
    denied = [c["claim_id"] for c in api.get("/claims", params={"denied": True, "limit": 5}).json()]
    paid = api.get("/claims", params={"denied": False, "limit": 1}).json()[0]["claim_id"]
    out = api.post("/batch/triage", json={"claim_ids": denied + [paid]}).json()
    assert out["n_claims"] == 5 and out["skipped_not_denied"] == [paid]
