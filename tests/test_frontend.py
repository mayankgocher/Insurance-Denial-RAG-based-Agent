"""
Stage 7: the Streamlit pages render, offline.

Streamlit's AppTest runs each page in-process; the API client is replaced
by a fake that returns canned responses shaped like the real ones (the real
API was exercised by hand and by scripts/frontend_smoke.py,
logs/stage-7-api-responses.txt). The tests check the main path of each page:
the form, a verdict with its colour, statistics as "k of n", the letter
button for a review case, the batch table and elbow, and the About page.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from frontend import api_client

PATIENTS = [{"patient_id": "MBR100000078", "payer": "CIGNA", "history": ["knee_replacement"],
             "label": "MBR100000078 · CIGNA · knee_replacement"},
            {"patient_id": "MBR100000017", "payer": "UHC", "history": [], "label": "MBR100000017 · UHC · none"}]
EXAMPLES = [{"id": "uhc_necessity", "title": "UHC medical-necessity denial", "why": "criteria not public",
             "kind": "claim", "claim_id": "SYN-26-000243", "payer": "UHC", "cpt": "27447", "carc": "50"}]


def analysis(verdict: str, *, letter: bool = False) -> dict:
    return {
        "claim": {"claim_id": "BLD-1", "payer": "MEDICARE", "insurance_type": "Medicare", "cpt": "97140",
                  "procedure": "physical therapy, manual therapy", "diagnosis": "Z00.00", "carc": "29",
                  "carc_description": "The time limit for filing has expired.", "rarcs": [], "amount": 150.0,
                  "service_from": "2025-08-01", "received_date": "2026-09-05", "subscriber_id": "MBR-NEW-PATIENT"},
        "category": "timely_filing",
        "verdict": {"verdict": verdict, "reason": "filed 400 days after service; limit 365 days (S1)",
                    "line": f"{verdict} — filed 400 days after service", "actions": ["Write off."],
                    "caveats": ["If this claim is secondary, verify before writing off."]},
        "facts": {"days_to_file": 400, "delay_reason": None, "category": "timely_filing", "needs": []},
        "rules": {"status": "ok", "pt_status": None, "summary": "12 months.", "errors": [],
                  "values": [{"name": "filing_limit", "value": 12.0, "unit": "months", "quote": "no later than 12 months",
                              "source_id": "S1", "accepted": True, "converted": 365, "reason": "12 months = 365 days"}],
                  "applied": {"filing_limit_days": 365}},
        "statistics": {"label": "12% (2 of 17 similar claims; same payer and denial code), small sample",
                       "level": "payer+carc", "recovered": 2, "finished": 17, "percent": 12, "small_sample": True,
                       "levels_tried": []},
        "explanation": {"text": "Filed after the 12-month limit [S1]; see the code [C1].", "status": "ok",
                        "removed_citations": [], "unsupported_numbers": []},
        "recommended_actions": ["Write off."],
        "sources": [{"id": "C1", "kind": "code_list", "title": "CARC/RARC code list", "section": None, "page": None,
                     "text": "CARC 29: The time limit for filing has expired."},
                    {"id": "S1", "kind": "passage", "label": "FILING RULES (Medicare manual)", "title": "Medicare",
                     "section": "70 - Time Limitations", "page": 12, "source_file": "cms.pdf", "chunk_id": "x",
                     "rerank_score": 5.1, "text": "Claims must be filed no later than 12 months."}],
        "retrieval_gaps": [],
        "appeal_letter": ({"generated": True, "note": "", "kind": "letter", "text": "Dear reviewer", "cited_source_ids": ["S1"],
                           "verify_before_sending": False, "unsupported_numbers": []} if letter else
                          {"generated": False, "note": "a letter can be drafted on request"}),
        "usage": {"llm_calls": 2, "prompt_tokens": 100, "completion_tokens": 20, "failed_calls": 0,
                  "seconds_by_step": {"retrieval": 1.0, "total": 4.0}, "total_seconds": 4.0},
    }


BATCH = {
    "n_claims": 6, "skipped_not_denied": [], "total_amount": 1200.0, "expected_recovery": 300.0,
    "claims_without_estimate": 0, "k": 3, "elbow": [{"k": 2, "inertia": 10.0}, {"k": 3, "inertia": 4.0},
                                                   {"k": 4, "inertia": 3.0}, {"k": 5, "inertia": 2.5}],
    "summary": {"text": "Start with cluster 1.", "status": "ok", "unsupported_numbers": []},
    "clusters": [{"rank": 1, "label": "Aetna · CARC 50 · 27447", "payer": "AETNA", "carc": "50", "cpt": "27447",
                  "count": 6, "total_amount": 1200.0, "expected_recovery": 300.0, "claims_without_estimate": 0,
                  "purity": {"payer": 1.0, "carc": 1.0, "cpt": 1.0, "all": 1.0},
                  "payer_breakdown": [{"payer": "AETNA", "name": "Aetna", "count": 6, "share": 1.0,
                                       "expected_recovery": 300.0}],
                  "claims": [{"claim_id": f"SYN-{i}", "payer": "AETNA", "carc": "50", "cpt": "27447", "amount": 200.0,
                              "recovery": "25% (2 of 8)", "has_estimate": True, "expected_recovery": 50.0}
                             for i in range(6)]}],
    "out_of_scope": "Deadline urgency is not part of the ranking yet (planned add-on).",
    "usage": {"llm_calls": 1, "prompt_tokens": 10, "completion_tokens": 5},
}


@pytest.fixture
def fake_api(monkeypatch):
    calls = []
    replies = {"/analysis/build": analysis("valid_denial"), "/analysis/claim": analysis("needs_human_review"),
               "/analysis/appeal-letter": analysis("needs_human_review", letter=True), "/batch/triage": BATCH}

    def get(path, params=None):
        return {"/patients": PATIENTS, "/examples": EXAMPLES}.get(path) or {"subscriber_id": "MBR100000017"}     # GET /claims/SYN-26-000243

    def post(path, body):
        calls.append((path, body))
        return replies[path]

    monkeypatch.setattr(api_client, "get", get)
    monkeypatch.setattr(api_client, "post", post)
    return calls


def claim_script():
    from frontend import claim_page
    claim_page.render()


def batch_script():
    from frontend import batch_page
    batch_page.render()


def about_script():
    from frontend import about_page
    about_page.render()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def markdown(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_claim_page_builds_a_late_filing_claim_and_shows_the_verdict(fake_api):
    at = AppTest.from_function(claim_script, default_timeout=30).run()
    assert not at.exception
    assert at.selectbox(key="f_carc").value == "29"                                  # default code: late filing
    received = next(d for d in at.date_input if d.label == "Received date").value
    assert (received - next(d for d in at.date_input if d.label == "Service date").value).days == 400
    button(at, "Analyze").click().run()
    path, body = fake_api[-1]
    assert path == "/analysis/build" and body["carc"] == "29" and body["received_date"] == "2026-09-05"
    text = markdown(at)
    assert "VALID DENIAL" in text and "#b42318" in text                           # red badge
    assert ":blue[**[S1]**]" in text                                               # citation marked
    assert any("2 of 17" in c.value for c in at.caption)                           # k of n
    assert at.metric[0].value == "12%"


def test_stored_example_is_sent_by_id_and_review_offers_a_letter(fake_api):
    at = AppTest.from_function(claim_script, default_timeout=30).run()
    at.selectbox(key="example_choice").select("uhc_necessity").run()
    assert at.selectbox(key="f_carc").value == "50" and at.selectbox(key="f_payer").value == "UHC"
    button(at, "Analyze").click().run()
    assert fake_api[-1] == ("/analysis/claim", {"claim_id": "SYN-26-000243"})
    assert "NEEDS HUMAN REVIEW" in markdown(at)
    button(at, "Draft an appeal letter anyway (verify before sending)").click().run()
    assert fake_api[-1] == ("/analysis/appeal-letter", {"claim": {"claim_id": "SYN-26-000243"}})
    assert any(t.value == "Dear reviewer" for t in at.text_area)


def test_free_text_sample_wording_fills_the_box_and_is_sent(fake_api):
    from frontend.claim_page import SAMPLE_WORDINGS
    at = AppTest.from_function(claim_script, default_timeout=30).run()
    at.radio(key="mode").set_value("Free-text reason").run()
    at.selectbox(key="t_sample").select("Missing information").run()
    assert at.text_area(key="t_text").value == SAMPLE_WORDINGS["Missing information"]
    fake_api_reply = {"mapping": {"text": "x", "code": None, "category": "other", "reason": "none fits",
                                  "status": "ok", "candidates": [], "tokens": 0},
                      "analysis": None, "note": "No candidate code fits the text."}
    import frontend.api_client as client
    client.post = lambda path, body: fake_api.append((path, body)) or fake_api_reply
    button(at, "Analyze").click().run()
    assert fake_api[-1][0] == "/analysis/free-text"
    assert fake_api[-1][1]["text"] == SAMPLE_WORDINGS["Missing information"]


def test_batch_page_shows_summary_table_and_breakdown(fake_api):
    at = AppTest.from_function(batch_script, default_timeout=30).run()
    assert at.number_input[0].value == 100 and at.number_input[1].value == 2026
    button(at, "Run triage").click().run()
    assert not at.exception
    assert fake_api[-1] == ("/batch/triage", {"sample": 100, "seed": 2026})
    assert "Start with cluster 1." in markdown(at)
    table = at.dataframe[0].value
    assert list(table["rank"]) == [1] and table["payers"][0] == "Aetna 6"
    assert any(m.label == "Expected recovery" and m.value == "$300" for m in at.metric)


def test_about_page_lists_limitations():
    at = AppTest.from_function(about_script, default_timeout=30).run()
    assert not at.exception and "Known limitations" in markdown(at)
