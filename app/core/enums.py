"""
Enumerations shared across the pipeline.

They subclass `str` so they compare equal to the plain strings used in the
generated data (e.g. `DenialCategory.PRIOR_AUTH == "prior_auth"`) and
serialise to JSON without extra work.
"""

from enum import Enum


class DenialCategory(str, Enum):
    """What kind of denial this is. Values match `ground_truth.denial_category`."""

    TIMELY_FILING = "timely_filing"
    PRIOR_AUTH = "prior_auth"
    MEDICAL_NECESSITY = "medical_necessity"
    MISSING_INFORMATION = "missing_information"
    DUPLICATE = "duplicate"
    CODING_ERROR = "coding_error"
    NON_COVERED = "non_covered"
    PATIENT_ELIGIBILITY = "patient_eligibility"
    CONTRACTUAL = "contractual"
    OTHER = "other"


class Verdict(str, Enum):
    """The deterministic verdict (CLAUDE.md §8). Never produced by the LLM."""

    VALID_DENIAL = "valid_denial"                  # the payer applied its rule correctly
    PROBABLE_PAYER_ERROR = "probable_payer_error"  # the facts say the denial looks wrong
    NEEDS_HUMAN_REVIEW = "needs_human_review"      # we cannot decide from the documents/data


class Payer(str, Enum):
    """Payer keys used as retrieval filters and database values."""

    AETNA = "AETNA"
    CIGNA = "CIGNA"
    UHC = "UHC"
    MEDICARE = "MEDICARE"
    ALL = "ALL"            # documents that apply to every payer (e.g. the CARC code list)


class DocType(str, Enum):
    """Document types in the corpus (CLAUDE.md §5)."""

    COVERAGE_POLICY = "coverage_policy"
    PAYER_MANUAL = "payer_manual"
    CMS_MANUAL = "cms_manual"
    CODE_REFERENCE = "code_reference"


class ProcedureFamily(str, Enum):
    """Procedure families that have coverage policies in the corpus."""

    KNEE_REPLACEMENT = "knee_replacement"
    HIP_REPLACEMENT = "hip_replacement"
    LUMBAR_MRI = "lumbar_mri"
