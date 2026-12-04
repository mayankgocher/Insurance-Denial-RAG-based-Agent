"""Unit tests for every lookup table in app/core (CLAUDE.md §6)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.core import routing
from app.core.carc import CONTRACTUAL_OVERRIDES, carc_table, category_for, get_carc, normalize_code
from app.core.config import Settings
from app.core.enums import DenialCategory, DocType, Payer, ProcedureFamily
from app.core.payers import PAYER_NAME_TO_KEY, payer_key
from app.core.procedures import (CONSERVATIVE_CARE_CPTS, DIAGNOSIS_FAMILIES, FORMAL_PT_CPTS, PROCEDURES,
                                 UNKNOWN_PROCEDURE_TEXT, diagnosis_text, family_for_cpt,
                                 family_for_diagnosis, procedure_text)
from app.core.rarc import RARC_TABLE, get_rarc, split_rarcs
from app.data import synthetic_generator as gen

CARC_JSON = Path("corpus/carc_denial_categories.json")


# ── CARC ──────────────────────────────────────────────────────────────────

def test_every_json_code_loaded():
    raw = json.loads(CARC_JSON.read_text(encoding="utf-8"))
    assert len(carc_table()) == len(raw) == 407


@pytest.mark.parametrize("code", sorted(CONTRACTUAL_OVERRIDES))
def test_contractual_overrides_applied(code):
    raw = json.loads(CARC_JSON.read_text(encoding="utf-8"))
    assert raw[code]["category"] == "OTHER"            # what the JSON says...
    assert category_for(code) == DenialCategory.CONTRACTUAL   # ...and what we use


@pytest.mark.parametrize("code, expected", [
    ("29", DenialCategory.TIMELY_FILING),
    ("197", DenialCategory.PRIOR_AUTH),
    ("50", DenialCategory.MEDICAL_NECESSITY),
    ("16", DenialCategory.MISSING_INFORMATION),
    ("18", DenialCategory.DUPLICATE),
    ("4", DenialCategory.CODING_ERROR),          # JSON "CODING" -> coding_error
    ("97", DenialCategory.CODING_ERROR),
    ("27", DenialCategory.PATIENT_ELIGIBILITY),  # JSON "COVERAGE_TERMINATED" -> patient_eligibility
    ("96", DenialCategory.NON_COVERED),
    ("204", DenialCategory.NON_COVERED),
    ("1", DenialCategory.OTHER),                 # deductible: OTHER, not overridden
])
def test_known_codes(code, expected):
    assert category_for(code) == expected


@pytest.mark.parametrize("code", ["9999", "ZZ", "", "  ", "N290"])
def test_unknown_code_is_other(code):
    assert get_carc(code) is None
    assert category_for(code) == DenialCategory.OTHER


def test_code_normalisation():
    assert normalize_code(" 029 ") == "29"
    assert normalize_code("a2") == "A2"
    assert category_for("045") == DenialCategory.CONTRACTUAL
    assert category_for("a2") == DenialCategory.CONTRACTUAL


def test_every_json_category_has_a_mapping():
    # Every category name in the file maps to an enum member (loading would raise otherwise),
    # and the mapped values are all real DenialCategory members.
    assert {e.category for e in carc_table().values()} <= set(DenialCategory)


def test_ai_note_is_never_in_citable_text():
    entry = get_carc("1")
    assert entry.internal_note                       # the JSON has a note for code 1
    assert entry.internal_note not in entry.citable_text()
    assert entry.citable_text() == "CARC 1: Deductible Amount"


def test_carc_category_matches_ground_truth_for_every_generated_denial(dataset):
    """The CARC table alone reproduces the generator's denial category on all denials."""
    denied = [r for r in dataset if not r["was_paid"]]
    mismatches = [(r["edi_835"]["claim"]["pc_ClaimID"], r["edi_835"]["adjustments"][0]["pcla_AdjustmentReason"],
                   r["ground_truth"]["denial_category"])
                  for r in denied
                  if category_for(r["edi_835"]["adjustments"][0]["pcla_AdjustmentReason"])
                  != r["ground_truth"]["denial_category"]]
    assert len(denied) == 878
    assert mismatches == []


# ── RARC ──────────────────────────────────────────────────────────────────

def test_rarc_table():
    assert get_rarc("N290").claim_field == "ec_RendProvNPI"
    assert get_rarc("m76").claim_field == "ec_PrincipalDiagnosis"
    assert get_rarc("N999") is None
    assert set(RARC_TABLE) == {"N290", "M76"}


def test_split_rarcs():
    assert split_rarcs("") == []
    assert split_rarcs(None) == []
    assert split_rarcs("N290") == ["N290"]
    assert split_rarcs("n290, M76") == ["N290", "M76"]


# ── Procedures ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cpt, family", [
    ("27447", ProcedureFamily.KNEE_REPLACEMENT), ("27446", ProcedureFamily.KNEE_REPLACEMENT),
    ("27130", ProcedureFamily.HIP_REPLACEMENT), ("27125", ProcedureFamily.HIP_REPLACEMENT),
    ("27132", ProcedureFamily.HIP_REPLACEMENT),
    ("72148", ProcedureFamily.LUMBAR_MRI), ("72149", ProcedureFamily.LUMBAR_MRI),
    ("72158", ProcedureFamily.LUMBAR_MRI),
])
def test_procedure_families(cpt, family):
    assert family_for_cpt(cpt) == family


@pytest.mark.parametrize("cpt", ["99213", "99214", "97110", "97140", "97161", "20610",
                                 "80053", "36415", "83036"])
def test_codes_without_family_are_none(cpt):
    assert cpt in PROCEDURES
    assert family_for_cpt(cpt) is None


def test_unknown_cpt():
    assert family_for_cpt("12345") is None
    assert procedure_text("12345") == UNKNOWN_PROCEDURE_TEXT


def test_procedure_and_diagnosis_text():
    assert procedure_text("27447") == "total knee replacement (knee arthroplasty)"
    assert procedure_text("72158") == "MRI of the lower spine without and with contrast"
    assert diagnosis_text("M17.11") == "osteoarthritis of the knee"
    assert diagnosis_text("M16.0") == "osteoarthritis of the hip"
    assert diagnosis_text("M51.16") == "low back pain / lumbar radiculopathy"
    assert family_for_diagnosis("E11.9") is None


def test_tables_match_the_generator():
    """The history check must use exactly the generator's definitions (CLAUDE.md §8)."""
    for family_name, fam in gen.PROCEDURE_FAMILIES.items():
        family = ProcedureFamily(family_name)
        assert set(fam["codes"]) == {c for c, p in PROCEDURES.items() if p.family == family}
        assert set(fam["diagnoses"]) == DIAGNOSIS_FAMILIES[family]
    assert CONSERVATIVE_CARE_CPTS == gen.CONSERVATIVE_CODES
    assert FORMAL_PT_CPTS == set(gen.PT_CODES)


def test_every_cpt_in_the_data_is_in_the_table(dataset):
    cpts = {r["edi_837"]["service_lines"][0]["cd_ProcedureCode"] for r in dataset}
    assert cpts <= set(PROCEDURES)


# ── Payers ────────────────────────────────────────────────────────────────

def test_payer_mapping():
    assert payer_key("Aetna") == Payer.AETNA
    assert payer_key("Cigna") == Payer.CIGNA
    assert payer_key("UnitedHealthcare") == Payer.UHC
    assert payer_key("Medicare Part B") == Payer.MEDICARE
    assert payer_key("unitedhealthcare") == Payer.UHC        # case-insensitive
    assert payer_key("UHC") == Payer.UHC                     # already a key
    assert payer_key("Blue Cross") is None                   # outside the corpus
    assert payer_key("ALL") is None                          # not a payer
    assert payer_key(None) is None


def test_every_payer_name_in_the_data_maps(dataset):
    names = {r["edi_837"]["claim_header"]["ec_PayerName"] for r in dataset}
    assert names == set(PAYER_NAME_TO_KEY)


# ── Routing ───────────────────────────────────────────────────────────────

def test_every_category_is_routed():
    for category in DenialCategory:
        assert len(routing.tasks_for(category)) >= 1, category


def test_routing_table_matches_claude_md():
    T, D = routing.QueryTemplate, DocType
    expected = {
        "timely_filing": [(D.PAYER_MANUAL, T.FILING), (D.CMS_MANUAL, T.FILING_GOOD_CAUSE)],
        "prior_auth": [(D.PAYER_MANUAL, T.PRIOR_AUTH)],
        "medical_necessity": [(D.COVERAGE_POLICY, T.NECESSITY_CRITERIA), (D.PAYER_MANUAL, T.APPEAL),
                              (D.CMS_MANUAL, T.APPEAL)],
        "missing_information": [(D.PAYER_MANUAL, T.CORRECTED_CLAIM)],
        "duplicate": [(D.PAYER_MANUAL, T.DUPLICATE)],
        "coding_error": [(D.PAYER_MANUAL, T.CODING)],
        "non_covered": [(D.PAYER_MANUAL, T.EXCLUSIONS)],
        "patient_eligibility": [(D.PAYER_MANUAL, T.ELIGIBILITY)],
        "contractual": [(D.PAYER_MANUAL, T.CONTRACT)],
        "other": [(D.PAYER_MANUAL, T.APPEAL)],
    }
    actual = {c.value: [(t.doc_type, t.template) for t in tasks] for c, tasks in routing.ROUTING_TABLE.items()}
    assert actual == expected


def test_every_template_is_defined_and_used():
    used = {t.template for tasks in routing.ROUTING_TABLE.values() for t in tasks}
    assert used == set(routing.QueryTemplate) == set(routing.QUERY_TEMPLATES)


def test_templates_render_without_placeholders_or_payer_names():
    payer_words = re.compile(r"aetna|cigna|united|uhc|medicare", re.I)
    for template in routing.QueryTemplate:
        for args in [("total knee replacement (knee arthroplasty)", "osteoarthritis of the knee"), (None, None)]:
            text = routing.render_query(template, *args)
            assert "{" not in text and "}" not in text
            assert not payer_words.search(text), (template, text)


def test_necessity_query_text():
    text = routing.render_query(routing.QueryTemplate.NECESSITY_CRITERIA,
                                procedure_text("27447"), diagnosis_text("M17.11"))
    assert text.startswith("medical necessity criteria for total knee replacement (knee arthroplasty) "
                           "in osteoarthritis of the knee:")


# ── Config ────────────────────────────────────────────────────────────────

def test_settings_defaults_and_env_override(monkeypatch):
    for var in ["LLM_API_KEY", "LLM_MODEL", "DATABASE_URL"]:
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert s.llm_api_key == ""
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///x.db")
    assert Settings(_env_file=None).database_url == "sqlite+aiosqlite:///x.db"
