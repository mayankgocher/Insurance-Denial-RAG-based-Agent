"""
Types shared by the deterministic checks (CLAUDE.md §8).

A check has two halves, matching pipeline steps 2 and 5:

    facts   = gather_facts(session, claim)      # step 2: code + database
    verdict = decide(facts, rules)              # step 5: code compares facts with rules

`rules` is what the Stage-1 LLM extraction read out of the retrieved policy
text (filing limit, weeks of conservative care). Only timely filing and
medical necessity need it; the other checks decide from facts alone. Tests
pass hand-written `ExtractedRules`, so every verdict path is testable
without an LLM.

All fact classes are plain frozen dataclasses so they can be shown to the
user and handed to the LLM as-is (`asdict`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Tuple

from app.core.enums import DenialCategory, Verdict


@dataclass(frozen=True, kw_only=True)
class ExtractedRules:
    """
    Values the Stage-1 extraction found in the retrieved policy text.

    None always means "the retrieved text does not state it". The checks
    never fill in a remembered value.

    Keyword-only: with several optional ints in a row, a positional call
    like ExtractedRules(True, 12, 6) silently puts 12 into the wrong field.
    """

    coverage_found: bool = False                 # did any coverage-policy chunk pass the reranker threshold?
    filing_limit_days: Optional[int] = None
    min_weeks: Optional[int] = None              # minimum weeks of conservative care
    min_formal_pt_weeks: Optional[int] = None    # minimum weeks of formal physical therapy within that
    # Is min_formal_pt_weeks trustworthy? True when the PT minimum was read from the text, or when the
    # criteria state a duration and no PT minimum ("not required": then None means no requirement).
    # False when the PT rule could not be established ("not found", or a stated value failed
    # verification): the check then abstains instead of judging on weeks alone (stage 4 carry-over).
    pt_rule_known: bool = True
    source: Optional[str] = None                 # short label for the reason line, e.g. "Cigna filing page"


@dataclass(frozen=True)
class VerdictResult:
    category: DenialCategory
    verdict: Verdict
    reason: str                                   # one machine-made line, without the verdict prefix
    actions: Tuple[str, ...] = ()                 # deterministic recommendations (the LLM may add wording, not change these)
    caveats: Tuple[str, ...] = ()                 # always-shown warnings

    @property
    def line(self) -> str:
        """e.g. 'valid_denial — filed 278 days after service; limit 90 days (Cigna filing page)'"""
        return f"{self.verdict.value} — {self.reason}"


# ── facts, one class per check ───────────────────────────────────────────

@dataclass(frozen=True)
class TimelyFilingFacts:
    service_from: Optional[date]
    received_date: Optional[date]
    days_to_file: Optional[int]                  # received − service_from; None if a date is missing
    delay_reason: Optional[str]                  # 837 delay reason code, if any
    category: DenialCategory = DenialCategory.TIMELY_FILING
    needs: Tuple[str, ...] = ("filing_limit_days",)


@dataclass(frozen=True)
class PriorAuthFacts:
    auth_number: Optional[str]                   # authorization number on the claim, if any
    category: DenialCategory = DenialCategory.PRIOR_AUTH
    needs: Tuple[str, ...] = ()

    @property
    def auth_present(self) -> bool:
        return bool(self.auth_number)


@dataclass(frozen=True)
class MedicalNecessityFacts:
    cpt: Optional[str]
    procedure_family: Optional[str]              # None -> no coverage policy exists for this service
    procedure_date: Optional[date]
    visit_count: int                             # conservative-care claims that count (CLAUDE.md §8)
    first_visit: Optional[date]
    conservative_weeks: int
    formal_pt_weeks: int
    visit_claim_ids: Tuple[str, ...] = ()
    category: DenialCategory = DenialCategory.MEDICAL_NECESSITY
    needs: Tuple[str, ...] = ("min_weeks", "min_formal_pt_weeks")


@dataclass(frozen=True)
class DuplicateFacts:
    frequency: Optional[str]                     # 1 original, 7 replacement, 8 void
    missing_keys: Tuple[str, ...]                # match keys absent from this claim (search impossible)
    prior_claim_id: Optional[str]                # earliest matching claim received earlier, if any
    prior_received: Optional[date]
    category: DenialCategory = DenialCategory.DUPLICATE
    needs: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RarcFieldStatus:
    rarc: str
    known: bool                                  # is the RARC in our table?
    claim_field: Optional[str]                   # 837 field it points at
    field_empty: Optional[bool]                  # None when unknown


@dataclass(frozen=True)
class MissingInfoFacts:
    rarcs: Tuple[RarcFieldStatus, ...]
    category: DenialCategory = DenialCategory.MISSING_INFORMATION
    needs: Tuple[str, ...] = ()


@dataclass(frozen=True)
class NoCheckFacts:
    """Categories without a deterministic check: the verdict is always human review."""

    category: DenialCategory
    carc: Optional[str]
    needs: Tuple[str, ...] = field(default=())
