"""
Routing table and query templates (CLAUDE.md §6.6).

The routing table decides *which documents to search* for a denial
category. It is code, not an LLM decision, so it is testable and every
category is guaranteed an entry (nothing falls through).

Each task is (doc_type, template). A task whose filter matches no
documents, e.g. `cms_manual` on an Aetna claim, simply returns nothing at
retrieval time and is dropped there.

Templates are prose because they feed semantic search. Payer names never
appear in the text: the payer is a metadata filter, and putting it in the
query would only add noise to the embedding.

The meaning of the CARC/RARC code itself is NOT retrieved: it comes
straight from the code tables and is always included in the LLM context.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

from app.core.enums import DenialCategory, DocType
from app.core.procedures import UNKNOWN_DIAGNOSIS_TEXT, UNKNOWN_PROCEDURE_TEXT


class QueryTemplate(str, Enum):
    FILING = "FILING"
    PRIOR_AUTH = "PRIOR_AUTH"
    NECESSITY_CRITERIA = "NECESSITY_CRITERIA"
    APPEAL = "APPEAL"
    CORRECTED_CLAIM = "CORRECTED_CLAIM"
    DUPLICATE = "DUPLICATE"
    CODING = "CODING"
    EXCLUSIONS = "EXCLUSIONS"
    ELIGIBILITY = "ELIGIBILITY"
    CONTRACT = "CONTRACT"


QUERY_TEMPLATES: Dict[QueryTemplate, str] = {
    QueryTemplate.FILING: "timely filing limit and claim submission deadline, exceptions and delay reason codes",
    QueryTemplate.PRIOR_AUTH: ("prior authorization requirements for {procedure_text}, retroactive authorization, "
                               "resubmitting a claim with the authorization number"),
    QueryTemplate.NECESSITY_CRITERIA: ("medical necessity criteria for {procedure_text} in {diagnosis_text}: "
                                       "required conservative treatment, duration of non-surgical management, "
                                       "physical therapy, imaging findings, documentation"),
    QueryTemplate.APPEAL: ("how to appeal a denied claim: appeal levels, filing deadline for the appeal, "
                           "required documentation"),
    QueryTemplate.CORRECTED_CLAIM: ("submitting a corrected claim for missing or invalid information, "
                                    "claim frequency code"),
    QueryTemplate.DUPLICATE: "duplicate claims, replacement and corrected claims, claim frequency codes",
    QueryTemplate.CODING: "modifier use and coding requirements, bundled services",
    QueryTemplate.EXCLUSIONS: "services excluded from coverage, non-covered services",
    QueryTemplate.ELIGIBILITY: "member eligibility verification, coverage termination, billing the correct payer",
    QueryTemplate.CONTRACT: "fee schedule, contracted rates, payment disputes",
}


@dataclass(frozen=True)
class RetrievalTask:
    doc_type: DocType
    template: QueryTemplate


_T, _D = QueryTemplate, DocType
ROUTING_TABLE: Dict[DenialCategory, Tuple[RetrievalTask, ...]] = {
    # Both timely-filing tasks use the FILING query. On cms_manual it finds the claim filing
    # limit (Medicare Claims Processing Manual ch. 1 §70) and its exceptions (§70.7). A separate
    # "good cause" query was dropped after stage 3: it pulled the ch. 29 deadlines for filing
    # *appeals*, which do not apply to a late claim (logs/stage-3-medicare-filing-probe.txt).
    DenialCategory.TIMELY_FILING: (RetrievalTask(_D.PAYER_MANUAL, _T.FILING),
                                   RetrievalTask(_D.CMS_MANUAL, _T.FILING)),
    DenialCategory.PRIOR_AUTH: (RetrievalTask(_D.PAYER_MANUAL, _T.PRIOR_AUTH),),
    DenialCategory.MEDICAL_NECESSITY: (RetrievalTask(_D.COVERAGE_POLICY, _T.NECESSITY_CRITERIA),
                                       RetrievalTask(_D.PAYER_MANUAL, _T.APPEAL),
                                       RetrievalTask(_D.CMS_MANUAL, _T.APPEAL)),
    DenialCategory.MISSING_INFORMATION: (RetrievalTask(_D.PAYER_MANUAL, _T.CORRECTED_CLAIM),),
    DenialCategory.DUPLICATE: (RetrievalTask(_D.PAYER_MANUAL, _T.DUPLICATE),),
    DenialCategory.CODING_ERROR: (RetrievalTask(_D.PAYER_MANUAL, _T.CODING),),
    DenialCategory.NON_COVERED: (RetrievalTask(_D.PAYER_MANUAL, _T.EXCLUSIONS),),
    DenialCategory.PATIENT_ELIGIBILITY: (RetrievalTask(_D.PAYER_MANUAL, _T.ELIGIBILITY),),
    DenialCategory.CONTRACTUAL: (RetrievalTask(_D.PAYER_MANUAL, _T.CONTRACT),),
    DenialCategory.OTHER: (RetrievalTask(_D.PAYER_MANUAL, _T.APPEAL),),
}


def tasks_for(category: DenialCategory) -> Tuple[RetrievalTask, ...]:
    return ROUTING_TABLE[DenialCategory(category)]


def render_query(template: QueryTemplate, procedure_text: Optional[str] = None,
                 diagnosis_text: Optional[str] = None) -> str:
    """Fill a template. Missing values get a neutral phrase rather than a guess."""
    return QUERY_TEMPLATES[template].format(
        procedure_text=procedure_text or UNKNOWN_PROCEDURE_TEXT,
        diagnosis_text=diagnosis_text or UNKNOWN_DIAGNOSIS_TEXT,
    )
