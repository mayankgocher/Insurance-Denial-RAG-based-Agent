"""
The manager summary for a triaged batch (CLAUDE.md §11): ONE LLM call per
batch, written from the numbers code computed (never one call per claim).

The model sees only cluster labels and totals: no claim ids, names, member
ids or NPIs, so there is nothing to redact (the call still goes through the
redacting `LLM.call`, with an empty redactor).

Checks in code: numbers in the summary that are not in the input are listed
in `unsupported_numbers` (flagged, not rewritten, as for the explanation).
If the model fails twice or is unreachable, a summary written by code from
the same numbers is returned instead (status "fallback").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from pydantic import BaseModel, ConfigDict, Field

from app.batch.triage import Cluster, TriageResult
from app.llm import prompts
from app.llm.client import LLM, LLMError
from app.llm.grounding import unsupported_numbers
from app.llm.redact import Redactor
from app.llm.structured import ask_json


class SummaryReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1)


@dataclass
class BatchSummary:
    text: str
    status: str                                   # ok | fallback
    unsupported_numbers: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def dollars(x: float) -> str:
    return f"${x:,.0f}"


def pct(x: float) -> str:
    return f"{int(x * 100 + 0.5)}%"


def cluster_line(c: Cluster) -> str:
    with_estimate = len(c.claims) - c.no_estimate
    return (f"{c.rank}. {c.label}: {len(c.claims)} claims, {dollars(c.total_amount)} billed, "
            f"expected recovery {dollars(c.expected_recovery)}; "
            f"claims with a recovery estimate: {with_estimate} of {len(c.claims)}; "
            f"label purity: payer {pct(c.purity['payer'])}, CARC {pct(c.purity['carc'])}, "
            f"CPT {pct(c.purity['cpt'])}")


def summary_input(result: TriageResult) -> str:
    return prompts.BATCH_SUMMARY_USER.format(
        n_claims=len(result.claims), total_amount=dollars(result.total_amount),
        expected_recovery=dollars(result.expected_recovery), no_estimate=result.no_estimate, k=result.k,
        clusters="\n".join(cluster_line(c) for c in result.clusters))


def fallback_summary(result: TriageResult) -> str:
    top = result.clusters[0]
    text = (f"{len(result.claims)} denied claims ({dollars(result.total_amount)} billed) fall into "
            f"{result.k} groups. Expected recovery, estimated from past recovery rates of similar claims, "
            f"is {dollars(result.expected_recovery)} in total. Start with **{top.label}**: "
            f"{len(top.claims)} claims, expected recovery {dollars(top.expected_recovery)}.")
    if result.no_estimate:
        text += f" {result.no_estimate} claims have no estimate (too few similar past claims) and count as $0."
    return text + "\n\n_(Written by code: the LLM summary was not available.)_"


def summarize(llm: LLM, result: TriageResult) -> BatchSummary:
    user = summary_input(result)
    messages = [{"role": "system", "content": prompts.BATCH_SUMMARY_SYSTEM}, {"role": "user", "content": user}]
    try:
        reply, errors = ask_json(llm, "batch summary", messages, Redactor(), SummaryReply, temperature=0.2)
    except LLMError as exc:
        return BatchSummary(fallback_summary(result), "fallback", errors=[str(exc)])
    if reply is None:
        return BatchSummary(fallback_summary(result), "fallback", errors=errors)
    return BatchSummary(reply.summary, "ok", unsupported_numbers(reply.summary, [user]), errors)
