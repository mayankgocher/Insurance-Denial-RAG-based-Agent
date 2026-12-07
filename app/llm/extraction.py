"""
Stage 1: extract thresholds from retrieved policy text (CLAUDE.md §10.1).

    outcome = extract_rules(llm, request, retrieval, redactor)
    verdict = checks.decide(facts, outcome.rules)

Only two categories need it: timely filing (the filing limit) and medical
necessity (minimum conservative care, minimum formal PT). Every other
category returns at once without calling the model.

The model reads; code decides what to believe. A value reaches the
verdict only if all of these hold (otherwise it becomes None, with a note
saying why):

  1. the reply is valid JSON for the schema below (one retry, then give up)
  2. `source_id` names a passage that was in the context
  3. `quote` occurs in that passage (whitespace/case-normalised)
  4. the quote contains the number itself
  5. medical necessity: the cited passage's section is not about a sibling
     procedure (partial vs total knee, ...; see procedures.SIBLING_SECTION_TERMS)
  6. timely filing: the quote is not the non-participating limit (providers
     are assumed participating, CLAUDE.md §4)

Units: the model reports the number and unit as written; code converts
(the model never does arithmetic):
  weeks  -> as is            months -> round(months * 52 / 12)   (3 -> 13)
  days   -> round(days / 7)  years  -> round(years * 52)
  filing limits are in days: days as is, weeks * 7, months -> round(months * 365 / 12)
  (12 -> 365), years * 365. "round" is half up (6 months -> 182.5 -> 183 days).
  formal PT stated as a share of the conservative period ("at least half"):
  ceil(share * min_weeks)    (0.5 of 12 -> 6)

Formal PT has three states (stage 4 carry-over):
  stated       -> min_formal_pt_weeks = the verified value
  not_required -> None = no PT requirement; only if the duration itself was verified
  not_found    -> pt_rule_known = False -> the check abstains (needs_human_review)
A "stated" value that fails verification also gives pt_rule_known = False,
so a PT rule the model saw but could not prove never silently passes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.checks.types import ExtractedRules
from app.core.enums import DenialCategory, DocType, Payer
from app.core.procedures import diagnosis_text, other_procedure_in_section, procedure_text
from app.llm import prompts
from app.llm.client import LLM, LLMError
from app.llm.grounding import chunk_index, normalise, quote_in_chunk, value_in_quote
from app.llm.redact import Redactor
from app.llm.structured import ask_json
from app.retrieval.documents import PAYER_DISPLAY
from app.retrieval.search import Candidate, RetrievalRequest, RetrievalResult

NON_PARTICIPATING = re.compile(r"non-?\s?participating|out-of-network|out of network")


# ── the JSON the model must return ──────────────────────────────────────

class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QuotedValue(_Strict):
    value: float = Field(gt=0)
    unit: str
    quote: str = Field(min_length=1)
    source_id: str = Field(pattern=r"^S\d+$")


class Duration(QuotedValue):
    unit: Literal["days", "weeks", "months", "years"]


class PTMinimum(QuotedValue):
    unit: Literal["days", "weeks", "months", "fraction_of_conservative"]


class FilingExtraction(_Strict):
    filing_limit: Optional[Duration]            # required key; null = not stated
    notes: str = ""


class NecessityExtraction(_Strict):
    min_conservative: Optional[Duration]        # required keys; null = not stated
    formal_pt_status: Literal["stated", "not_required", "not_found"]
    min_formal_pt: Optional[PTMinimum]
    matched_section: Optional[str] = None
    criteria_summary: str = ""

    @model_validator(mode="after")
    def _pt_value_matches_status(self):
        if self.formal_pt_status == "stated" and self.min_formal_pt is None:
            raise ValueError('formal_pt_status is "stated" but min_formal_pt is null')
        if self.formal_pt_status != "stated" and self.min_formal_pt is not None:
            raise ValueError('min_formal_pt must be null unless formal_pt_status is "stated"')
        return self


# ── what Stage 1 hands to the rest of the pipeline ──────────────────────

@dataclass
class CheckedValue:
    """One extracted value and what code made of it. Shown to Stage 2 and in the UI."""

    name: str                       # filing_limit | min_conservative | min_formal_pt
    value: float
    unit: str
    quote: str
    source_id: str
    accepted: bool
    converted: Optional[int] = None  # days for filing_limit, weeks otherwise
    reason: str = ""                 # why it was rejected, or how it was converted


@dataclass
class ExtractionOutcome:
    rules: ExtractedRules
    status: str                      # ok | not_needed | no_passages | invalid_output | llm_error
    values: List[CheckedValue] = field(default_factory=list)
    pt_status: Optional[str] = None  # stated | not_required | not_found (medical necessity only)
    summary: str = ""
    errors: List[str] = field(default_factory=list)

    def describe(self) -> str:
        """Plain-text summary for the Stage 2 prompt."""
        if self.status == "not_needed":
            return "(not needed for this denial category)"
        lines = [f"status: {self.status}"]
        for v in self.values:
            verdict = f"accepted -> {v.converted}" if v.accepted else f"REJECTED ({v.reason})"
            lines.append(f'- {v.name}: {v.value:g} {v.unit} [{v.source_id}] "{v.quote}" — {verdict}'
                         + (f"; {v.reason}" if v.accepted and v.reason else ""))
        if self.pt_status:
            lines.append(f"- formal physical therapy requirement: {self.pt_status}")
        if self.summary:
            lines.append(f"- summary: {self.summary}")
        return "\n".join(lines)


# ── unit conversion (pure, unit-tested) ─────────────────────────────────

def round_half_up(x: float) -> int:
    """Python's round() rounds halves to even (182.5 -> 182); a policy reader expects 183."""
    return math.floor(x + 0.5)


def to_weeks(value: float, unit: str) -> int:
    factor = {"weeks": 1, "months": 52 / 12, "days": 1 / 7, "years": 52}.get(unit)
    if factor is None:
        raise ValueError(f"not a duration unit: {unit}")
    return round_half_up(value * factor)


def to_days(value: float, unit: str) -> int:
    factor = {"days": 1, "weeks": 7, "months": 365 / 12, "years": 365}.get(unit)
    if factor is None:
        raise ValueError(f"not a duration unit: {unit}")
    return round_half_up(value * factor)


# ── entry point ─────────────────────────────────────────────────────────

NEEDS_EXTRACTION = {DenialCategory.TIMELY_FILING, DenialCategory.MEDICAL_NECESSITY}


def extract_rules(llm: LLM, request: RetrievalRequest, retrieval: RetrievalResult,
                  redactor: Redactor) -> ExtractionOutcome:
    category = DenialCategory(request.category)
    coverage_found = any(t.kept for t in retrieval.tasks if t.task.doc_type == DocType.COVERAGE_POLICY)
    if category not in NEEDS_EXTRACTION:
        return ExtractionOutcome(ExtractedRules(coverage_found=coverage_found), "not_needed")

    passages = chunk_index(retrieval)
    relevant = passages if category == DenialCategory.TIMELY_FILING else {
        sid: c for sid, c in passages.items() if c.metadata.get("doc_type") == DocType.COVERAGE_POLICY.value}
    if not relevant:
        # Nothing passed the reranker threshold: nothing to read, so nothing is extracted (no call made).
        return ExtractionOutcome(ExtractedRules(coverage_found=coverage_found, pt_rule_known=False),
                                 "no_passages", pt_status="not_found" if category != DenialCategory.TIMELY_FILING
                                 else None, summary="no policy passages passed the relevance threshold")

    payer_name = PAYER_DISPLAY[Payer(request.payer)]
    messages = [{"role": "system", "content": prompts.EXTRACTION_SYSTEM}]
    try:
        if category == DenialCategory.TIMELY_FILING:
            messages.append({"role": "user", "content": prompts.FILING_USER.format(
                payer_name=payer_name, context=retrieval.format_context())})
            parsed, errors = ask_json(llm, "stage1: filing limit", messages, redactor, FilingExtraction)
            if parsed is None:
                return ExtractionOutcome(ExtractedRules(), "invalid_output", errors=errors)
            return _filing_outcome(parsed, passages, errors)

        messages.append({"role": "user", "content": prompts.NECESSITY_USER.format(
            payer_name=payer_name, cpt=request.cpt or "(none)", procedure_text=procedure_text(request.cpt or ""),
            diagnosis_text=diagnosis_text(request.diagnosis or ""), context=retrieval.format_context())})
        parsed, errors = ask_json(llm, "stage1: necessity criteria", messages, redactor, NecessityExtraction)
        if parsed is None:
            return ExtractionOutcome(ExtractedRules(coverage_found=coverage_found, pt_rule_known=False),
                                     "invalid_output", errors=errors)
        return _necessity_outcome(parsed, passages, request.cpt or "", coverage_found, errors)
    except LLMError as exc:
        return ExtractionOutcome(ExtractedRules(coverage_found=coverage_found,
                                                pt_rule_known=category != DenialCategory.MEDICAL_NECESSITY),
                                 "llm_error", errors=[str(exc)])


# ── verification ────────────────────────────────────────────────────────

def _check(name: str, v: QuotedValue, passages: Dict[str, Candidate], *, cpt: Optional[str] = None,
           filing: bool = False) -> CheckedValue:
    out = CheckedValue(name, v.value, v.unit, v.quote, v.source_id, accepted=False)
    chunk = passages.get(v.source_id)
    if chunk is None:
        out.reason = f"cites {v.source_id}, which is not one of the passages given"
    elif not quote_in_chunk(v.quote, chunk.text):
        out.reason = f"quote not found in {v.source_id}"
    elif not value_in_quote(v.value, v.quote):
        out.reason = f"the quote does not contain the value {v.value:g}"
    elif cpt and (other := other_procedure_in_section(cpt, chunk.metadata.get("section", ""))):
        out.reason = f"{v.source_id} is a section about a different procedure ('{other}')"
    elif filing and NON_PARTICIPATING.search(normalise(v.quote)):
        out.reason = "the quote is the non-participating limit; the provider is assumed participating"
    else:
        out.accepted = True
    return out


def _source_label(chunk: Candidate) -> str:
    return f"{chunk.metadata.get('title', chunk.metadata.get('source_file'))}, {chunk.source_id}"


def _filing_outcome(parsed: FilingExtraction, passages: Dict[str, Candidate], errors: List[str]) -> ExtractionOutcome:
    values: List[CheckedValue] = []
    limit_days, source = None, None
    if parsed.filing_limit is not None:
        cv = _check("filing_limit", parsed.filing_limit, passages, filing=True)
        if cv.accepted:
            cv.converted = to_days(cv.value, cv.unit)
            if cv.unit != "days":
                cv.reason = f"{cv.value:g} {cv.unit} = {cv.converted} days"
            limit_days, source = cv.converted, _source_label(passages[cv.source_id])
        values.append(cv)
    return ExtractionOutcome(ExtractedRules(filing_limit_days=limit_days, source=source), "ok", values,
                             summary=parsed.notes, errors=errors)


def _necessity_outcome(parsed: NecessityExtraction, passages: Dict[str, Candidate], cpt: str,
                       coverage_found: bool, errors: List[str]) -> ExtractionOutcome:
    # The criteria are judged only on coverage-policy passages (a manual's appeal section is no criterion).
    coverage = {sid: c for sid, c in passages.items() if c.metadata.get("doc_type") == DocType.COVERAGE_POLICY.value}
    values: List[CheckedValue] = []
    min_weeks, source = None, None
    if parsed.min_conservative is not None:
        cv = _check("min_conservative", parsed.min_conservative, coverage, cpt=cpt)
        if cv.accepted:
            cv.converted = to_weeks(cv.value, cv.unit)
            if cv.unit != "weeks":
                cv.reason = f"{cv.value:g} {cv.unit} = {cv.converted} weeks"
            min_weeks, source = cv.converted, _source_label(coverage[cv.source_id])
        values.append(cv)

    pt_weeks: Optional[int] = None
    pt_known = False
    if parsed.formal_pt_status == "stated":
        cv = _check("min_formal_pt", parsed.min_formal_pt, coverage, cpt=cpt)
        if cv.accepted and cv.unit == "fraction_of_conservative":
            if min_weeks is None:
                cv.accepted, cv.reason = False, "a share of the conservative period, but that period is unknown"
            elif not 0 < cv.value <= 1:
                cv.accepted, cv.reason = False, f"a share must be between 0 and 1, got {cv.value:g}"
            else:
                cv.converted = math.ceil(cv.value * min_weeks)
                cv.reason = f"{cv.value:g} of {min_weeks} weeks = {cv.converted} weeks (rounded up)"
        elif cv.accepted:
            cv.converted = to_weeks(cv.value, cv.unit)
        if cv.accepted:
            pt_weeks, pt_known = cv.converted, True
        values.append(cv)
    elif parsed.formal_pt_status == "not_required":
        # "No PT minimum" is only believable if the criteria themselves were found and verified.
        pt_known = min_weeks is not None
    # not_found -> pt_known stays False

    rules = ExtractedRules(coverage_found=coverage_found, min_weeks=min_weeks, min_formal_pt_weeks=pt_weeks,
                           pt_rule_known=pt_known, source=source)
    return ExtractionOutcome(rules, "ok", values, pt_status=parsed.formal_pt_status,
                             summary=parsed.criteria_summary, errors=errors)
