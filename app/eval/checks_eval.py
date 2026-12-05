"""
EVALUATION ONLY. Compares check verdicts with the generator's ground truth.

This module reads `ground_truth`, so nothing in the analysis pipeline may
import it (CLAUDE.md §12). It is used by tests and `scripts/eval_checks.py`.

Timely filing and medical necessity need thresholds that, in production,
the Stage-1 LLM extracts from retrieved text. Here they are hand-supplied:
`CORPUS_STATED_RULES` holds exactly what CLAUDE.md §5 says the corpus states
(and None where it says "not stated"). They live here, not in app/core, so
the pipeline can never use a remembered value instead of the documents.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession

from app.checks.runner import decide, gather_facts
from app.checks.types import ExtractedRules
from app.core.enums import DenialCategory
from app.core.procedures import family_for_cpt
from app.db import queries
from app.db.extract import orm_to_row

_KNEE_HIP = ("knee_replacement", "hip_replacement")

# CLAUDE.md §5 "What the corpus does and does not state".
FILING_RULES: Dict[str, ExtractedRules] = {
    "AETNA": ExtractedRules(filing_limit_days=None),
    "CIGNA": ExtractedRules(filing_limit_days=90, source="Cigna filing page (hand-supplied)"),
    "UHC": ExtractedRules(filing_limit_days=None),
    "MEDICARE": ExtractedRules(filing_limit_days=365, source="CMS manual ch. 1, 12 months (hand-supplied)"),
}

NECESSITY_RULES: Dict[Tuple[str, str], ExtractedRules] = {}
for fam in _KNEE_HIP:
    # Aetna: >=12 weeks, at least half of it formal PT -> 6 weeks.
    NECESSITY_RULES[("AETNA", fam)] = ExtractedRules(coverage_found=True, min_weeks=12, min_formal_pt_weeks=6,
                                                     source="Aetna CPB (hand-supplied)")
    # Cigna: >=3 months provider-directed care -> 13 weeks; no separate formal-PT minimum.
    NECESSITY_RULES[("CIGNA", fam)] = ExtractedRules(coverage_found=True, min_weeks=13,
                                                     source="Cigna CMM (hand-supplied)")
    # UHC: the policy exists but defers its criteria to InterQual (not public) -> nothing stated.
    NECESSITY_RULES[("UHC", fam)] = ExtractedRules(coverage_found=True)
NECESSITY_RULES[("AETNA", "lumbar_mri")] = ExtractedRules(coverage_found=True, min_weeks=6,
                                                          source="Aetna CPB 0236 (hand-supplied)")
NECESSITY_RULES[("CIGNA", "lumbar_mri")] = ExtractedRules(coverage_found=True, min_weeks=6,
                                                          source="Cigna spine imaging (hand-supplied)")
# UHC lumbar MRI and all Medicare: no coverage document in the corpus -> coverage_found=False.


def corpus_stated_rules(category: DenialCategory, payer: Optional[str], cpt: Optional[str]) -> Optional[ExtractedRules]:
    if category == DenialCategory.TIMELY_FILING:
        return FILING_RULES.get(payer or "")
    if category == DenialCategory.MEDICAL_NECESSITY:
        family = family_for_cpt(cpt or "")
        return NECESSITY_RULES.get((payer or "", family.value if family else ""), ExtractedRules(coverage_found=False))
    return None


@dataclass
class EvalRow:
    claim_id: str
    category: str
    scenario: str
    expected: str
    predicted: str
    reason: str


async def evaluate_denials(session: AsyncSession, records: Iterable[Dict[str, Any]],
                           categories: Optional[Iterable[str]] = None) -> List[EvalRow]:
    """Run gather + decide on every denied record (optionally only some categories)."""
    wanted = set(categories) if categories else None
    out: List[EvalRow] = []
    for r in records:
        gt = r["ground_truth"]
        if r["was_paid"] or (wanted and gt["denial_category"] not in wanted):
            continue
        claim = await queries.get_claim(session, r["edi_835"]["claim"]["pc_ClaimID"])
        row = orm_to_row(claim)
        facts = await gather_facts(session, row)
        rules = corpus_stated_rules(facts.category, row["payer"], row["cpt"])
        result = decide(facts, rules)
        out.append(EvalRow(claim.claim_id, gt["denial_category"], gt["scenario"], gt["expected_verdict"],
                           result.verdict.value, result.line))
    return out


def confusion(rows: Iterable[EvalRow]) -> Dict[str, Counter]:
    """category -> Counter[(expected, predicted)]"""
    table: Dict[str, Counter] = {}
    for r in rows:
        table.setdefault(r.category, Counter())[(r.expected, r.predicted)] += 1
    return table
