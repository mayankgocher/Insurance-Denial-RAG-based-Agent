"""
Recovery statistics from claim history (CLAUDE.md §9).

A *finished* denial is a denied claim whose outcome is `recovered` or
`written_off`; `pending` denials and paid claims are excluded.

    recovery_rate = recovered / finished      (within a cohort)

Cohorts are tried from most to least specific; the first with at least
MIN_FINISHED finished denials is used:

    1. payer + CARC + CPT
    2. payer + CARC
    3. CARC only
    4. none -> no estimate ("too few similar claims")

The count is always returned with the rate ("50% (4 of 8 similar claims)")
and `small_sample` is set when n < SMALL_SAMPLE. These numbers go to the
LLM to mention; it never computes or changes them.

The claim being analysed can be left out of its own cohort
(`exclude_claim_id`). For a stored, finished claim its outcome is the very
thing being estimated, so counting it would leak the answer into the
estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.carc import normalize_code
from app.db.models import Claim

MIN_FINISHED = 8          # fewer than this and the level is skipped
SMALL_SAMPLE = 20         # below this the estimate is flagged as a small sample
FINISHED_OUTCOMES = ("recovered", "written_off")


class StatsLevel(str, Enum):
    PAYER_CARC_CPT = "payer+carc+cpt"
    PAYER_CARC = "payer+carc"
    CARC = "carc"
    NONE = "none"


LEVEL_TEXT = {
    StatsLevel.PAYER_CARC_CPT: "same payer, denial code and procedure",
    StatsLevel.PAYER_CARC: "same payer and denial code",
    StatsLevel.CARC: "same denial code, all payers",
    StatsLevel.NONE: "no estimate",
}


@dataclass(frozen=True)
class RecoveryEstimate:
    level: StatsLevel
    recovered: int
    finished: int
    small_sample: bool
    levels_tried: Tuple[Tuple[str, int], ...]   # (level, finished count) for every level looked at

    @property
    def rate(self) -> Optional[float]:
        return self.recovered / self.finished if self.level != StatsLevel.NONE else None

    @property
    def percent(self) -> Optional[int]:
        """Rounded half up (Python's round() would turn 0.125 into 12, not 13)."""
        return int(self.rate * 100 + 0.5) if self.rate is not None else None

    @property
    def label(self) -> str:
        if self.level == StatsLevel.NONE:
            return f"no estimate: too few similar claims (fewer than {MIN_FINISHED} finished denials)"
        text = f"{self.percent}% ({self.recovered} of {self.finished} similar claims; {LEVEL_TEXT[self.level]})"
        return text + (", small sample" if self.small_sample else "")

    @property
    def sentence(self) -> str:
        """
        The statistics as one finished sentence, for the explanation prompt.
        The model is told to reuse it word for word, so it never has to
        describe the numbers itself (it once called a 44% recovery rate a
        44% denial rate: logs/stage-7 PROGRESS entry). "Recovered" in the
        data means the appeal was overturned and the claim paid.
        """
        if self.level == StatsLevel.NONE:
            return (f"No recovery estimate: fewer than {MIN_FINISHED} similar denials have a final outcome.")
        text = (f"{self.recovered} of {self.finished} similar denials ({self.percent}%) were later paid after appeal "
                f"({LEVEL_TEXT[self.level]})")
        return text + ("; small sample." if self.small_sample else ".")


async def _counts(session: AsyncSession, payer: Optional[str], carc: str, cpt: Optional[str],
                  exclude_claim_id: Optional[str]) -> Tuple[int, int]:
    """(recovered, finished) for one cohort."""
    stmt = (select(func.count(), func.coalesce(func.sum(case((Claim.outcome == "recovered", 1), else_=0)), 0))
            .where(Claim.was_paid.is_(False), Claim.outcome.in_(FINISHED_OUTCOMES), Claim.carc == carc))
    if payer is not None:
        stmt = stmt.where(Claim.payer == payer)
    if cpt is not None:
        stmt = stmt.where(Claim.cpt == cpt)
    if exclude_claim_id:
        stmt = stmt.where(Claim.claim_id != exclude_claim_id)
    finished, recovered = (await session.execute(stmt)).one()
    return int(recovered), int(finished)


async def recovery_estimate(session: AsyncSession, *, payer: Optional[str], carc: str, cpt: Optional[str],
                            exclude_claim_id: Optional[str] = None) -> RecoveryEstimate:
    """Walk the fallback chain and return the first level with enough finished denials."""
    carc = normalize_code(carc)
    levels: List[Tuple[StatsLevel, Optional[str], Optional[str]]] = []
    if payer and cpt:
        levels.append((StatsLevel.PAYER_CARC_CPT, payer, cpt))
    if payer:
        levels.append((StatsLevel.PAYER_CARC, payer, None))
    levels.append((StatsLevel.CARC, None, None))

    tried = []
    for level, level_payer, level_cpt in levels:
        recovered, finished = await _counts(session, level_payer, carc, level_cpt, exclude_claim_id)
        tried.append((level.value, finished))
        if finished >= MIN_FINISHED:
            return RecoveryEstimate(level, recovered, finished, finished < SMALL_SAMPLE, tuple(tried))
    return RecoveryEstimate(StatsLevel.NONE, 0, 0, False, tuple(tried))
