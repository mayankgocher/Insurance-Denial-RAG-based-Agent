"""
Batch triage end to end (what POST /batch/triage runs):

    claim ids (or a random sample of stored denials)
      -> load the claims, keep the denied ones
      -> recovery estimate per claim (§9, the same function the single-claim analysis uses)
      -> cluster and rank (triage.py, code only)
      -> one LLM call for the manager summary (summary.py)

Each claim's estimate leaves the claim itself out of its cohort, exactly as
the single-claim analysis does: for a stored claim whose outcome is known,
counting it would put the answer into its own estimate.
"""

from __future__ import annotations

import asyncio
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.batch.summary import BatchSummary, summarize
from app.batch.triage import BatchClaim, Cluster, TriageResult, triage
from app.core.enums import Payer
from app.db.models import Claim
from app.llm.client import LLM, ChatClient
from app.retrieval.documents import PAYER_DISPLAY
from app.stats.recovery import recovery_estimate

DEFAULT_SAMPLE_SEED = 2026


@dataclass
class BatchOutcome:
    result: TriageResult
    summary: BatchSummary
    llm: LLM
    skipped: List[str] = field(default_factory=list)        # ids given that are not denied claims


async def denied_claim_ids(session: AsyncSession) -> List[str]:
    stmt = select(Claim.claim_id).where(Claim.was_paid.is_(False)).order_by(Claim.claim_id)
    return list((await session.scalars(stmt)).all())


async def sample_ids(session: AsyncSession, n: int, seed: int = DEFAULT_SAMPLE_SEED) -> List[str]:
    ids = await denied_claim_ids(session)
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


async def load_batch(session: AsyncSession, claim_ids: Sequence[str]) -> tuple:
    """(BatchClaims for the denied claims, ids skipped because they were paid). Unknown ids raise KeyError."""
    rows = {c.claim_id: c for c in (await session.scalars(select(Claim).where(Claim.claim_id.in_(claim_ids)))).all()}
    missing = [i for i in claim_ids if i not in rows]
    if missing:
        raise KeyError(missing)
    batch, skipped = [], []
    for claim_id in dict.fromkeys(claim_ids):                  # keep order, drop repeats
        c = rows[claim_id]
        if c.was_paid or not c.carc:
            skipped.append(claim_id)
            continue
        est = await recovery_estimate(session, payer=c.payer, carc=c.carc, cpt=c.cpt, exclude_claim_id=c.claim_id)
        batch.append(BatchClaim(c.claim_id, c.payer or "UNKNOWN", c.carc, c.cpt or "none", float(c.amount), est))
    return batch, skipped


async def run_batch(session: AsyncSession, claim_ids: Sequence[str], chat_client: ChatClient) -> BatchOutcome:
    batch, skipped = await load_batch(session, claim_ids)
    result = await asyncio.to_thread(triage, batch)
    llm = LLM(chat_client)
    summary = await asyncio.to_thread(summarize, llm, result)
    return BatchOutcome(result, summary, llm, skipped)


def payer_breakdown(cluster: Cluster) -> List[Dict[str, Any]]:
    """
    Claims per payer in one cluster, most first. Clusters follow denial type
    and cost (the §11 weights put the CARC first), so payers are often mixed;
    this is where the payer detail is shown instead of in the cluster label.
    """
    counts = Counter(c.payer for c in cluster.claims)
    out = []
    for payer, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        try:
            name = PAYER_DISPLAY[Payer(payer)]
        except ValueError:
            name = payer
        out.append({"payer": payer, "name": name, "count": n, "share": round(n / len(cluster.claims), 3),
                    "expected_recovery": round(sum(c.expected_recovery for c in cluster.claims if c.payer == payer), 2)})
    return out


def outcome_json(outcome: BatchOutcome) -> Dict[str, Any]:
    """The API/UI shape: summary, the elbow curve, ranked clusters (with their claims), usage."""
    r = outcome.result
    recs = outcome.llm.records
    return {
        "n_claims": len(r.claims), "skipped_not_denied": outcome.skipped,
        "total_amount": round(r.total_amount, 2), "expected_recovery": round(r.expected_recovery, 2),
        "claims_without_estimate": r.no_estimate,
        "k": r.k, "elbow": [{"k": k, "inertia": round(i, 3)} for k, i in r.inertia],
        "summary": {"text": outcome.summary.text, "status": outcome.summary.status,
                    "unsupported_numbers": outcome.summary.unsupported_numbers},
        "clusters": [{
            "rank": c.rank, "label": c.label, "payer": c.payer, "carc": c.carc, "cpt": c.cpt,
            "count": len(c.claims), "total_amount": round(c.total_amount, 2),
            "expected_recovery": round(c.expected_recovery, 2), "claims_without_estimate": c.no_estimate,
            "purity": {k: round(v, 3) for k, v in c.purity.items()},
            "payer_breakdown": payer_breakdown(c),
            "claims": [{"claim_id": b.claim_id, "payer": b.payer, "carc": b.carc, "cpt": b.cpt,
                        "amount": b.amount, "recovery": b.estimate.label, "has_estimate": b.has_estimate,
                        "expected_recovery": round(b.expected_recovery, 2)}
                       for b in sorted(c.claims, key=lambda b: -b.expected_recovery)],
        } for c in r.clusters],
        "out_of_scope": "Deadline urgency is not part of the ranking yet (planned add-on).",
        "usage": {"llm_calls": len(recs), "prompt_tokens": sum(x.prompt_tokens for x in recs),
                  "completion_tokens": sum(x.completion_tokens for x in recs)},
    }
