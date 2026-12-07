"""
Appeal letter (CLAUDE.md §10.3).

When:
  - probable_payer_error            -> generated
  - needs_human_review              -> only on request (a UI button); marked
                                       "VERIFY BEFORE SENDING"
  - valid_denial                    -> never (those get a corrected-claim or
                                       write-off recommendation instead)

The model writes with placeholders ({{PATIENT_NAME}}, {{MEMBER_ID}},
{{PROVIDER_NPI}}); code fills them in afterwards (`Redactor.restore`), so
the identifiers never reach the model. Medicare letters are requests for
redetermination (the first level of Medicare appeal).

Checks in code (one retry if any fails):
  - the letter must rely on at least one passage that was in the context
    (`cited_source_ids`), when there are passages;
  - the letter must not claim that anything is enclosed or attached: the
    model cannot know what the billing office will send ([ENCLOSURES] is
    left for them);
  - the letter must not mention passage ids ("see S2"): [S2] and 【S2】
    markers are removed by code, any other form is sent back.
Numbers not found in the input are flagged.

Two situations get an extra instruction, because the stage-4 live run showed
the model filling the gap otherwise (logs/stage-4-live-run1.txt):
  - no passages: it invented an "Aetna policy" on duplicates -> told not to
    refer to any payer policy at all;
  - review case on request: it argued the UHC policy "does not include any
    requirement", when the criteria were simply not in the corpus -> told
    not to claim the criteria are met and to ask the payer which criteria
    it applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.checks.types import VerdictResult
from app.core.carc import get_carc
from app.core.enums import Payer, Verdict
from app.core.procedures import procedure_text
from app.llm import prompts
from app.llm.client import LLM
from app.llm.explanation import render_facts
from app.llm.extraction import ExtractionOutcome
from app.llm.grounding import BARE_SOURCE_ID, chunk_index, strip_invalid_citations, unsupported_numbers
from app.llm.redact import Redactor
from app.llm.structured import ask_json
from app.retrieval.documents import PAYER_DISPLAY
from app.retrieval.search import RetrievalRequest, RetrievalResult

VERIFY_BANNER = "VERIFY BEFORE SENDING — the system could not confirm that this denial is wrong.\n\n"


# "enclosed", "enclosing", "attached", "attaching" - not "[ENCLOSURES]", the placeholder we ask for.
ENCLOSURE_CLAIM = re.compile(r"\b(enclos(ed|ing)|attach(ed|ing))\b", re.IGNORECASE)

NO_PASSAGES_GUIDANCE = (
    "No policy passages passed the relevance threshold. Do not describe, quote or refer to any payer "
    "policy, manual or rule. Base the letter only on the claim facts and the denial code meaning.")
REVIEW_GUIDANCE = (
    "The system could NOT confirm that this denial is wrong. Do not claim that the criteria are met, or "
    "that the policy has no requirement. State the claim facts, ask the payer to identify the specific "
    "criteria or policy section it applied, and request reconsideration.")


class AppealNotAllowed(ValueError):
    """Appeal letters are not written for valid denials, or for review cases unless requested."""


class AppealReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    letter: str = Field(min_length=50)
    cited_source_ids: List[str] = Field(default_factory=list)


@dataclass
class AppealLetter:
    text: str                                 # placeholders filled in, banner added if needed
    kind: str
    cited_source_ids: List[str]
    verify_before_sending: bool
    unsupported_numbers: List[str] = field(default_factory=list)
    removed_citations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def letter_kind(payer: Payer) -> str:
    if Payer(payer) == Payer.MEDICARE:
        return "a request for redetermination (the first level of Medicare appeal)"
    return "a first-level appeal (request for reconsideration)"


def draft_appeal(llm: LLM, *, row: Mapping[str, Any], verdict: VerdictResult, facts: Any,
                 extraction: ExtractionOutcome, retrieval: RetrievalResult, request: RetrievalRequest,
                 redactor: Redactor, on_request: bool = False) -> Optional[AppealLetter]:
    """None if the model could not produce a valid letter. Raises AppealNotAllowed when not warranted."""
    if verdict.verdict == Verdict.VALID_DENIAL:
        raise AppealNotAllowed("no appeal letter for a valid denial; see the recommended actions")
    if verdict.verdict == Verdict.NEEDS_HUMAN_REVIEW and not on_request:
        raise AppealNotAllowed("for needs_human_review a letter is drafted only on request")

    passages = chunk_index(retrieval)
    carc = get_carc(request.carc or "")
    kind = letter_kind(request.payer)
    service = row.get("service_from")
    user = prompts.APPEAL_USER.format(
        letter_kind=kind, payer_name=PAYER_DISPLAY[Payer(request.payer)], claim_id=row.get("claim_id") or "(unknown)",
        carc=request.carc or "(none)", carc_text=carc.description if carc else "(not in the code list)",
        cpt=request.cpt or "(none)", procedure_text=procedure_text(request.cpt or ""),
        service_date=service.isoformat() if service else "(unknown)", reason=verdict.reason,
        facts=render_facts(facts), rules=extraction.describe(),
        context=retrieval.format_context() or "(no passages passed the relevance threshold)",
        guidance=appeal_guidance(verdict, has_passages=bool(passages)),
    )
    messages = [{"role": "system", "content": prompts.APPEAL_SYSTEM}, {"role": "user", "content": user}]

    def validate(reply: AppealReply) -> None:
        if passages and not any(sid in passages for sid in reply.cited_source_ids):
            raise ValueError("cited_source_ids must include at least one passage id from the message "
                             f"({', '.join(passages)})")
        bare = BARE_SOURCE_ID.search(remove_passage_ids(reply.letter)[0])
        if bare:
            raise ValueError(f'the letter mentions the passage id "{bare.group(0)}": name the document and '
                             "section heading in words instead")
        claim = ENCLOSURE_CLAIM.search(reply.letter)
        if claim:
            raise ValueError(f'the letter says "{claim.group(0)}": do not say that anything is enclosed or '
                             "attached; write [ENCLOSURES] where the enclosures belong")

    reply, errors = ask_json(llm, "appeal letter", messages, redactor, AppealReply, validate=validate,
                             temperature=0.3)
    if reply is None:
        return None
    body, removed = remove_passage_ids(reply.letter)
    verify = verdict.verdict == Verdict.NEEDS_HUMAN_REVIEW
    text = (VERIFY_BANNER if verify else "") + redactor.restore(body)
    return AppealLetter(text=text, kind=kind, cited_source_ids=[s for s in reply.cited_source_ids if s in passages],
                        verify_before_sending=verify, removed_citations=removed,
                        unsupported_numbers=unsupported_numbers(body, [m["content"] for m in messages]),
                        errors=errors)


def appeal_guidance(verdict: VerdictResult, *, has_passages: bool) -> str:
    """Extra instructions for the two situations where the model tended to fill the gap."""
    lines = []
    if verdict.verdict == Verdict.NEEDS_HUMAN_REVIEW:
        lines.append(REVIEW_GUIDANCE)
    if not has_passages:
        lines.append(NO_PASSAGES_GUIDANCE)
    return "".join(f"Important: {line}\n" for line in lines)


# "(see S1)", "(S2, S4)", "(see S2 and S4)" - a passage id in parentheses, nothing else.
PAREN_SOURCE_IDS = re.compile(r"[ \t]*\((?:see[ \t]+)?S\d+(?:[ \t]*(?:,|and)[ \t]*S\d+)*\)")


def remove_passage_ids(letter: str) -> Tuple[str, List[str]]:
    """
    Passage ids mean nothing to the payer (the letter names documents in
    words), so code removes them: [S2], 【S2】 and parenthesised "(see S2)".
    The live run showed the model repeating "(see S1)" even after being told
    not to, and a cosmetic slip should not cost the user the letter. An id
    left in running text ("as S2 states") is not removed: the sentence would
    break, so `validate` sends that back to the model.
    Returns (text, removed ids).
    """
    body, removed = strip_invalid_citations(letter, valid=())
    for m in PAREN_SOURCE_IDS.finditer(body):
        removed.extend(BARE_SOURCE_ID.findall(m.group(0)))
    return PAREN_SOURCE_IDS.sub("", body), removed
