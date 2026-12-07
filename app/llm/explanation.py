"""
Stage 2: the plain-language explanation (CLAUDE.md §10.2).

The model gets everything code already decided (verdict, reason, facts,
verified Stage-1 values, statistics, recommended actions) plus the labeled
passages, and writes the explanation with [S#] citations. It may not change
the verdict or introduce numbers.

Checks in code, after the reply:
  - every [S#] / [C#] must name a passage or code given in the message;
    others are stripped and listed in `removed_citations`
  - numbers in the text that appear nowhere in the input are listed in
    `unsupported_numbers` (flagged for the UI and the logs, not rewritten:
    a rewrite could change the meaning of the sentence)
  - the model's actions are added AFTER the actions code recommended,
    which are always shown first and never replaced

If the reply is invalid twice, or the model is unreachable, the result is a
fallback that shows the code's verdict line and says the explanation is
missing. The verdict itself never depends on this stage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.checks.types import ExtractedRules, MedicalNecessityFacts, TimelyFilingFacts, VerdictResult
from app.core.carc import get_carc
from app.core.enums import Payer
from app.core.procedures import procedure_text
from app.core.rarc import get_rarc
from app.llm import prompts
from app.llm.client import LLM, LLMError
from app.llm.extraction import ExtractionOutcome
from app.llm.grounding import chunk_index, strip_invalid_citations, unsupported_numbers
from app.llm.redact import Redactor
from app.llm.structured import ask_json
from app.retrieval.documents import PAYER_DISPLAY
from app.retrieval.search import RetrievalRequest, RetrievalResult

_HIDDEN_FACT_FIELDS = {"category", "needs"}


class ExplanationReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explanation: str = Field(min_length=1)
    recommended_actions: List[str] = Field(default_factory=list)


@dataclass
class Explanation:
    text: str
    actions: List[str]                       # code's actions first, then the model's additions
    status: str                              # ok | fallback
    removed_citations: List[str] = field(default_factory=list)
    unsupported_numbers: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def code_sources(carc: Optional[str], rarcs) -> Dict[str, str]:
    """[C1] = the CARC's official text, [C2]... = known RARCs. Cited as 'CARC/RARC code list'."""
    out: Dict[str, str] = {}
    entry = get_carc(carc or "")
    out["C1"] = entry.citable_text() if entry else f"CARC {carc}: (not in the code list)"
    for i, code in enumerate(rarcs or (), start=2):
        r = get_rarc(code)
        out[f"C{i}"] = r.citable_text() if r else f"RARC {code}: (not in our remark-code table)"
    return out


def render_facts(facts: Any) -> str:
    data = asdict(facts) if is_dataclass(facts) else dict(facts)
    lines = []
    for key, value in data.items():
        if key in _HIDDEN_FACT_FIELDS:
            continue
        if isinstance(value, date):
            value = value.isoformat()
        elif isinstance(value, (list, tuple)):
            value = ", ".join(str(v) if not is_dataclass(v) else str(asdict(v)) for v in value) or "(none)"
        lines.append(f"- {key}: {value if value is not None else '(none)'}")
    return "\n".join(lines)


def _weeks(n: int) -> str:
    return f"{n} week" + ("" if n == 1 else "s")


def computed_differences(facts: Any, rules: Optional[ExtractedRules]) -> List[str]:
    """
    The differences the model used to work out itself ("exceeds the limit by
    35 days"), computed here so it never has to. Only for the two checks that
    compare a fact with an extracted threshold, and only when both are known.
    """
    if rules is None:
        return []
    out: List[str] = []
    if isinstance(facts, TimelyFilingFacts) and facts.days_to_file is not None and rules.filing_limit_days:
        diff = facts.days_to_file - rules.filing_limit_days
        out.append(f"filed {diff} days after the filing limit" if diff > 0
                   else f"filed {-diff} days before the filing limit ran out")
    if isinstance(facts, MedicalNecessityFacts):
        for name, have, need in (("conservative care", facts.conservative_weeks, rules.min_weeks),
                                 ("formal physical therapy", facts.formal_pt_weeks, rules.min_formal_pt_weeks)):
            if need is not None:
                short = need - have
                if short > 0:
                    out.append(f"{_weeks(short)} short of the minimum {name}")
                elif short < 0:
                    out.append(f"{_weeks(-short)} above the minimum {name}")
                else:
                    out.append(f"exactly the minimum {name}")
    return out


def gap_messages(retrieval: RetrievalResult) -> List[str]:
    return [t.message for t in retrieval.tasks if t.status in ("below_threshold", "no_procedure_family") and t.message]


def explain(llm: LLM, *, verdict: VerdictResult, facts: Any, extraction: ExtractionOutcome,
            stats_sentence: Optional[str], retrieval: RetrievalResult, request: RetrievalRequest,
            redactor: Redactor) -> Explanation:
    codes = code_sources(request.carc, request.rarcs)
    passages = chunk_index(retrieval)
    gaps = gap_messages(retrieval)
    user = prompts.EXPLANATION_USER.format(
        verdict=verdict.verdict.value, reason=verdict.reason, category=verdict.category.value,
        payer_name=PAYER_DISPLAY[Payer(request.payer)], cpt=request.cpt or "(none)",
        procedure_text=procedure_text(request.cpt or ""), facts=render_facts(facts),
        differences="\n".join(f"- {d}" for d in computed_differences(facts, extraction.rules)) or "(none)",
        rules=extraction.describe(), stats=stats_sentence or "(not computed)",
        actions="\n".join(f"- {a}" for a in verdict.actions) or "(none)",
        caveats="".join(f"Caveat to include: {c}\n" for c in verdict.caveats),
        codes="\n".join(f"[{cid}] {text}" for cid, text in codes.items()),
        gaps="".join(f"No guidance: {g}\n" for g in gaps) + ("\n" if gaps else ""),
        context=retrieval.format_context() or "(no passages passed the relevance threshold)",
    )
    messages = [{"role": "system", "content": prompts.EXPLANATION_SYSTEM}, {"role": "user", "content": user}]
    try:
        reply, errors = ask_json(llm, "stage2: explanation", messages, redactor, ExplanationReply, temperature=0.2)
    except LLMError as exc:
        reply, errors = None, [str(exc)]
    if reply is None:
        return Explanation(text=f"**{verdict.line}**\n\n_The written explanation could not be generated; "
                                "the verdict and reason above were decided by code._",
                           actions=list(verdict.actions), status="fallback", errors=errors)

    valid_ids = set(passages) | set(codes)
    text, removed = strip_invalid_citations(reply.explanation, valid_ids)
    extra_actions = []
    for a in reply.recommended_actions:
        a, more = strip_invalid_citations(a, valid_ids)
        removed += more
        if a.strip() and a.strip() not in verdict.actions:
            extra_actions.append(a.strip())
    return Explanation(text=text, actions=list(verdict.actions) + extra_actions, status="ok",
                       removed_citations=removed,
                       unsupported_numbers=unsupported_numbers(text + " " + " ".join(extra_actions),
                                                               [m["content"] for m in messages]),
                       errors=errors)
