"""
The analysis pipeline for one denied claim (CLAUDE.md §8):

    1. category  = CARC table                       (code)
    2. facts     = the category's check             (code + database)
    3. chunks    = retrieval per routing table      (RAG)
    4. rules     = Stage-1 LLM extraction -> JSON   (LLM, validated)
    5. verdict   = compare facts with rules         (code)
    6. stats     = recovery statistics              (code + database)
    7. text      = Stage-2 LLM explanation          (LLM, cites [S#])
    8. letter    = appeal letter, if warranted      (LLM)

Every step already exists in its own module; this file only runs them in
order and collects the results (with timings and token counts) into one
`Analysis` that the API returns as JSON.

The input is a claim row: a dict of `claims` columns (`extract.claim_row`
for a posted or built claim, `extract.orm_to_row` for a stored one).

Retrieval and the LLM calls are synchronous (models on the CPU, an HTTP
client); they run in a worker thread (`asyncio.to_thread`) so the API's
event loop is not blocked while they work.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.checks.runner import decide, gather_facts
from app.checks.types import VerdictResult
from app.core.carc import category_for, get_carc
from app.core.enums import Verdict
from app.core.procedures import procedure_text
from app.llm.appeal import AppealLetter, draft_appeal
from app.llm.client import LLM, ChatClient, LLMError
from app.llm.explanation import Explanation, code_sources, explain
from app.llm.extraction import ExtractionOutcome, extract_rules
from app.llm.redact import Redactor
from app.retrieval.search import RetrievalRequest, RetrievalResult, Retriever
from app.stats.recovery import RecoveryEstimate, recovery_estimate


class UnavailableClient:
    """
    Stands in for the LLM client when no key/model is configured. Every call
    raises LLMError, which each LLM step already turns into its safe
    fallback (extraction -> review, explanation -> fallback text, no letter).
    So the deterministic parts of the analysis still work without a key.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def complete(self, messages, *, temperature, json_mode):
        raise LLMError(f"LLM not configured: {self.reason}")


@dataclass
class Services:
    """The long-lived things a request needs (loaded once at API start-up)."""

    retriever: Retriever
    chat_client: ChatClient


@dataclass
class Analysis:
    row: Mapping[str, Any]
    request: RetrievalRequest
    facts: Any
    retrieval: RetrievalResult
    extraction: ExtractionOutcome
    verdict: VerdictResult
    stats: RecoveryEstimate
    explanation: Explanation
    letter: Optional[AppealLetter]
    letter_note: str
    llm: LLM
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def total_seconds(self) -> float:
        """Wall-clock time of the whole analysis."""
        return self.timings.get("total", 0.0)

    def usage(self) -> Dict[str, Any]:
        recs = self.llm.records
        return {"llm_calls": len(recs),
                "prompt_tokens": sum(r.prompt_tokens for r in recs),
                "completion_tokens": sum(r.completion_tokens for r in recs),
                "failed_calls": sum(bool(r.error) for r in recs),
                "seconds_by_step": self.timings, "total_seconds": self.total_seconds}

    def to_json(self) -> Dict[str, Any]:
        """Everything the UI shows, as plain JSON types. Identifiers appear here (this is the user's own
        data); they were only removed from what was sent to the LLM."""
        r, carc = self.row, get_carc(self.request.carc or "")
        return {
            "claim": {"claim_id": r.get("claim_id"), "payer": r.get("payer"), "insurance_type": r.get("insurance_type"),
                      "cpt": r.get("cpt"), "procedure": procedure_text(r.get("cpt") or ""),
                      "diagnosis": r.get("principal_diagnosis"), "carc": r.get("carc"),
                      "carc_description": carc.description if carc else None, "rarcs": list(self.request.rarcs),
                      "amount": r.get("amount"), "service_from": _plain(r.get("service_from")),
                      "received_date": _plain(r.get("received_date")), "subscriber_id": r.get("subscriber_id")},
            "category": self.verdict.category.value,
            "verdict": {"verdict": self.verdict.verdict.value, "reason": self.verdict.reason,
                        "line": self.verdict.line, "actions": list(self.verdict.actions),
                        "caveats": list(self.verdict.caveats)},
            "facts": _plain(self.facts),
            "rules": {"status": self.extraction.status, "pt_status": self.extraction.pt_status,
                      "summary": self.extraction.summary, "values": _plain(self.extraction.values),
                      "applied": _plain(self.extraction.rules), "errors": self.extraction.errors},
            "statistics": {"label": self.stats.label, "level": self.stats.level.value,
                           "recovered": self.stats.recovered, "finished": self.stats.finished,
                           "percent": self.stats.percent, "small_sample": self.stats.small_sample,
                           "levels_tried": [list(t) for t in self.stats.levels_tried]},
            "explanation": {"text": self.explanation.text, "status": self.explanation.status,
                            "removed_citations": self.explanation.removed_citations,
                            "unsupported_numbers": self.explanation.unsupported_numbers},
            "recommended_actions": self.explanation.actions,
            "sources": sources_json(self.retrieval, self.request),
            "retrieval_gaps": [t.message for t in self.retrieval.tasks if t.message],
            "appeal_letter": letter_json(self.letter, self.letter_note),
            "usage": self.usage(),
        }


def _plain(value: Any) -> Any:
    """Dataclasses, enums, dates, tuples -> JSON types."""
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, date):
        return value.isoformat()
    return value


def sources_json(retrieval: RetrievalResult, request: RetrievalRequest) -> List[Dict[str, Any]]:
    """Every citable source: [C#] code meanings, then [S#] passages with their full text (for the UI)."""
    out = [{"id": cid, "kind": "code_list", "title": "CARC/RARC code list", "section": None, "page": None,
            "text": text} for cid, text in code_sources(request.carc, request.rarcs).items()]
    for label, chunks in retrieval.sections():
        for c in chunks:
            out.append({"id": c.source_id, "kind": "passage", "label": label, "title": c.metadata.get("title"),
                        "section": c.metadata.get("section"), "page": c.metadata.get("page"),
                        "source_file": c.metadata.get("source_file"), "chunk_id": c.chunk_id,
                        "rerank_score": round(c.rerank_score, 2) if c.rerank_score is not None else None,
                        "text": c.text})
    return out


def letter_json(letter: Optional[AppealLetter], note: str) -> Dict[str, Any]:
    if letter is None:
        return {"generated": False, "note": note}
    return {"generated": True, "note": note, "kind": letter.kind, "text": letter.text,
            "verify_before_sending": letter.verify_before_sending, "cited_source_ids": letter.cited_source_ids,
            "unsupported_numbers": letter.unsupported_numbers}


async def analyze(session: AsyncSession, row: Mapping[str, Any], services: Services, *,
                  letter_on_request: bool = False) -> Analysis:
    """
    Run steps 1-8 on one claim row.

    The letter (step 8) is drafted for probable_payer_error, and for
    needs_human_review only when `letter_on_request` is True (the UI's
    "draft a letter anyway" button). Never for valid_denial (CLAUDE.md §10.3).
    """
    llm = LLM(services.chat_client)            # one per analysis, so its records are this claim's usage
    redactor = Redactor.from_row(row)
    timings: Dict[str, float] = {}

    def clock(step: str, t0: float) -> None:
        timings[step] = round(time.perf_counter() - t0, 2)

    t_start = t = time.perf_counter()
    category_for(row.get("carc") or "")                                   # 1 (also inside gather_facts)
    request = RetrievalRequest.from_row(row)
    facts = await gather_facts(session, row)                              # 2
    clock("facts", t)

    t = time.perf_counter()
    retrieval = await asyncio.to_thread(services.retriever.retrieve, request)   # 3
    clock("retrieval", t)

    t = time.perf_counter()
    extraction = await asyncio.to_thread(extract_rules, llm, request, retrieval, redactor)   # 4
    clock("extraction", t)

    verdict = decide(facts, extraction.rules)                             # 5

    t = time.perf_counter()
    stats = await recovery_estimate(session, payer=row.get("payer"), carc=row.get("carc") or "",
                                    cpt=row.get("cpt"), exclude_claim_id=row.get("claim_id"))   # 6
    clock("statistics", t)

    t = time.perf_counter()
    explanation = await asyncio.to_thread(                                # 7
        lambda: explain(llm, verdict=verdict, facts=facts, extraction=extraction, stats_sentence=stats.sentence,
                        retrieval=retrieval, request=request, redactor=redactor))
    clock("explanation", t)

    letter, note = None, ""                                               # 8
    v = verdict.verdict
    if v == Verdict.VALID_DENIAL:
        note = "No appeal letter for a valid denial; see the recommended actions."
    elif v == Verdict.NEEDS_HUMAN_REVIEW and not letter_on_request:
        note = "Needs human review: a letter can be drafted on request, marked 'verify before sending'."
    else:
        t = time.perf_counter()
        try:
            letter = await asyncio.to_thread(
                lambda: draft_appeal(llm, row=row, verdict=verdict, facts=facts, extraction=extraction,
                                     retrieval=retrieval, request=request, redactor=redactor,
                                     on_request=letter_on_request))
        except LLMError as exc:
            letter, note = None, f"The letter could not be drafted: {exc}"
        clock("appeal_letter", t)
        if letter is None and not note:
            note = "The model did not produce a valid letter after one retry."

    clock("total", t_start)
    return Analysis(row, request, facts, retrieval, extraction, verdict, stats, explanation, letter, note, llm,
                    timings)
