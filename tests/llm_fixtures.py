"""
Helpers for the offline LLM tests: a scripted fake chat client and small
hand-built retrieval results whose passages use the real corpus wording.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple, Union

from app.core.enums import DenialCategory, DocType, Payer
from app.core.routing import QueryTemplate, RetrievalTask
from app.llm.client import LLM, LLMError, LLMResponse
from app.retrieval.search import Candidate, RetrievalRequest, RetrievalResult, TaskResult

Reply = Union[str, dict, Exception]


class FakeChatClient:
    """Returns the scripted replies in order (dicts are sent as JSON) and records every request."""

    def __init__(self, replies: Sequence[Reply] = ()) -> None:
        self.replies: List[Reply] = list(replies)
        self.requests: List[dict] = []

    def complete(self, messages, *, temperature, json_mode) -> LLMResponse:
        self.requests.append({"messages": [dict(m) for m in messages], "temperature": temperature,
                              "json_mode": json_mode})
        if not self.replies:
            raise AssertionError("FakeChatClient: no reply scripted for this call")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        return LLMResponse(text=text, model="fake", prompt_tokens=100, completion_tokens=20, latency_s=0.01)

    @property
    def calls(self) -> int:
        return len(self.requests)

    def all_text(self) -> str:
        return "\n".join(m["content"] for r in self.requests for m in r["messages"])


def fake_llm(*replies: Reply) -> Tuple[LLM, FakeChatClient]:
    client = FakeChatClient(replies)
    return LLM(client), client


def passage(source_id: str, text: str, *, payer: str, doc_type: DocType, section: str,
            title: str, source_file: str = "x.pdf") -> Candidate:
    meta = {"payer": payer, "doc_type": doc_type.value, "section": section, "title": title,
            "source_file": source_file}
    return Candidate(chunk_id=f"{source_file}#{source_id}", text=f"{title} > {section}\n\n{text}", metadata=meta,
                     dense_rank=1, bm25_rank=1, rrf_score=0.1, rerank_score=3.0, source_id=source_id)


def retrieval(request: RetrievalRequest, *tasks: Tuple[DocType, QueryTemplate, List[Candidate]]) -> RetrievalResult:
    results = []
    for doc_type, template, kept in tasks:
        results.append(TaskResult(task=RetrievalTask(doc_type, template), label=template.value, query="q",
                                  keyword_query="k", where={}, status="ok" if kept else "below_threshold",
                                  message="" if kept else "No specific guidance found in the payer's documents.",
                                  candidates=list(kept), kept=list(kept)))
    return RetrievalResult(request=request, tasks=results)


# ── corpus-like passages ────────────────────────────────────────────────

CIGNA_TOTAL_KNEE = ("Total knee replacement is considered medically necessary when ALL of the following are met: "
                    "• Failure of provider-directed non-surgical management for at least three (3) months' "
                    "duration ◦ Criteria exception: Provider-directed non-surgical management may be waived.")
CIGNA_PARTIAL_KNEE = ("Partial knee replacement (medial, lateral, or patellofemoral) is considered medically "
                      "necessary when ALL of the following: • Failure of provider-directed non-surgical management "
                      "for at least three (3) months' duration")
AETNA_KNEE = ("Members with osteoarthritis, traumatic arthritis, or avascular necrosis should have at least 12 weeks "
              "of non-surgical treatment documented in the medical record (at least 24 weeks for persons with a "
              "relative contraindication) - with at least half of the necessary conservative therapy consisting "
              "of formal physical therapy (in-person with a licensed physical therapist).")
CIGNA_FILING = ("When to File Your Claims\nIf you are... | submit by...\n"
                "A participating health care provider | 90 days after the date of service\n"
                "A non-participating health care provider | 180 days after the date of service")
CMS_FILING = ("70 - Time Limitations for Filing Part A and Part B Claims. Claims must be filed with the appropriate "
              "Medicare claims processing contractor no later than 12 months, or 1 calendar year, after the date "
              "services were furnished.")
APPEAL_MANUAL = "You may submit a written appeal within 180 days of the date of the initial payment decision."


def cigna_knee_request(cpt: str = "27447") -> RetrievalRequest:
    return RetrievalRequest(category=DenialCategory.MEDICAL_NECESSITY, payer=Payer.CIGNA, cpt=cpt,
                            diagnosis="M17.11", carc="50")


def cigna_knee_retrieval(cpt: str = "27447") -> RetrievalResult:
    return retrieval(
        cigna_knee_request(cpt),
        (DocType.COVERAGE_POLICY, QueryTemplate.NECESSITY_CRITERIA, [
            passage("S1", CIGNA_TOTAL_KNEE, payer="CIGNA", doc_type=DocType.COVERAGE_POLICY,
                    section="Total Knee Replacement > Total Knee Replacement Indications > CMM.JT.IN.311",
                    title="Cigna CMM-311: Knee Replacement/Arthroplasty"),
            passage("S2", CIGNA_PARTIAL_KNEE, payer="CIGNA", doc_type=DocType.COVERAGE_POLICY,
                    section="Partial Knee Replacement > Partial Knee Replacement Indications > CMM.JT.IN.311",
                    title="Cigna CMM-311: Knee Replacement/Arthroplasty")]),
        (DocType.PAYER_MANUAL, QueryTemplate.APPEAL, [
            passage("S3", APPEAL_MANUAL, payer="CIGNA", doc_type=DocType.PAYER_MANUAL, section="Appeals",
                    title="Cigna: In-network provider manual")]),
    )


def aetna_knee_retrieval() -> RetrievalResult:
    request = RetrievalRequest(category=DenialCategory.MEDICAL_NECESSITY, payer=Payer.AETNA, cpt="27447",
                               diagnosis="M17.11", carc="50")
    return retrieval(request, (DocType.COVERAGE_POLICY, QueryTemplate.NECESSITY_CRITERIA, [
        passage("S1", AETNA_KNEE, payer="AETNA", doc_type=DocType.COVERAGE_POLICY, section="Policy > Medical Necessity",
                title="Aetna CPB 0660: Knee Arthroplasty", source_file="aetna__coverage__knee.html")]))


def filing_retrieval(payer: Payer) -> RetrievalResult:
    request = RetrievalRequest(category=DenialCategory.TIMELY_FILING, payer=payer, cpt="99213", carc="29")
    if payer == Payer.MEDICARE:
        return retrieval(request, (DocType.PAYER_MANUAL, QueryTemplate.FILING, []),
                         (DocType.CMS_MANUAL, QueryTemplate.FILING, [
                             passage("S1", CMS_FILING, payer="MEDICARE", doc_type=DocType.CMS_MANUAL,
                                     section="Chapter 1 > 70 - Time Limitations",
                                     title="Medicare Claims Processing Manual")]))
    return retrieval(request, (DocType.PAYER_MANUAL, QueryTemplate.FILING, [
        passage("S1", CIGNA_FILING, payer="CIGNA", doc_type=DocType.PAYER_MANUAL, section="When to File Your Claims",
                title="Cigna: Claims Submission, Payments, and Filing", source_file="cigna__manual__filing.html")]))


def value(v: float, unit: str, quote: str, sid: str = "S1") -> Dict:
    return {"value": v, "unit": unit, "quote": quote, "source_id": sid}


def necessity_reply(min_conservative: Optional[Dict], status: str, pt: Optional[Dict] = None) -> Dict:
    return {"min_conservative": min_conservative, "formal_pt_status": status, "min_formal_pt": pt,
            "matched_section": "Total Knee Replacement Indications", "criteria_summary": "summary"}


ROW = {"claim_id": "SYN-26-000001", "subscriber_id": "MBR100000078", "patient_first": "Will",
       "patient_last": "Tanaka", "rendering_npi": "1234567893", "billing_npi": "1987654321", "service_from": None}

__all__ = ["FakeChatClient", "LLMError"]
