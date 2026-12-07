"""
Free-text denial reason -> CARC code (CLAUDE.md §10.4).

Some payers send prose ("service not authorized prior to rendering")
instead of a code. This is the only place the LLM influences the category,
and only by choosing among retrieved official codes:

  1. the `codes` collection is searched with the text -> top 5 candidates
     (Retriever.search_codes; passed in here, so this module needs no index)
  2. the model picks one candidate code or "none" (constrained, validated
     against the candidate list; one retry)
  3. the category comes from the CARC table; "none" or failure -> other
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict

from app.core.carc import category_for, normalize_code
from app.core.enums import DenialCategory
from app.llm import prompts
from app.llm.client import LLM, LLMError
from app.llm.redact import Redactor
from app.llm.structured import ask_json


class CodeChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    reason: str = ""


@dataclass
class FreeTextMapping:
    text: str
    candidates: List[Tuple[str, str, float]]
    code: Optional[str]                 # a candidate code, or None for "none"
    category: DenialCategory
    reason: str
    status: str                         # ok | invalid_output | llm_error | no_candidates
    errors: List[str] = field(default_factory=list)


def map_free_text(llm: LLM, text: str, candidates: Sequence[Tuple[str, str, float]],
                  redactor: Optional[Redactor] = None) -> FreeTextMapping:
    cands = list(candidates)
    if not cands:
        return FreeTextMapping(text, cands, None, DenialCategory.OTHER, "no candidate codes found", "no_candidates")
    allowed = {normalize_code(c) for c, _, _ in cands}

    def must_be_a_candidate(choice: CodeChoice) -> None:
        if choice.code.strip().lower() != "none" and normalize_code(choice.code) not in allowed:
            raise ValueError(f"code must be one of {sorted(allowed)} or \"none\", got {choice.code!r}")

    messages = [{"role": "system", "content": prompts.FREE_TEXT_SYSTEM},
                {"role": "user", "content": prompts.FREE_TEXT_USER.format(
                    text=" ".join(text.split()), candidates="\n".join(f"- {c}: {d}" for c, d, _ in cands))}]
    try:
        choice, errors = ask_json(llm, "free-text CARC mapping", messages, redactor or Redactor.empty(),
                                  CodeChoice, validate=must_be_a_candidate)
    except LLMError as exc:
        return FreeTextMapping(text, cands, None, DenialCategory.OTHER, "", "llm_error", [str(exc)])
    if choice is None:
        return FreeTextMapping(text, cands, None, DenialCategory.OTHER, "", "invalid_output", errors)
    if choice.code.strip().lower() == "none":
        return FreeTextMapping(text, cands, None, DenialCategory.OTHER, choice.reason, "ok", errors)
    code = normalize_code(choice.code)
    return FreeTextMapping(text, cands, code, category_for(code), choice.reason, "ok", errors)
