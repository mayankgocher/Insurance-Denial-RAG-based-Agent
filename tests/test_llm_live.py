"""
Live LLM test (CLAUDE.md §2 rule 6): needs LLM_API_KEY / LLM_MODEL in .env and network.
Skipped by default (pytest.ini adds -m "not live"). Run with:  python -m pytest -m live

The full live check is scripts/llm_smoke.py (logs/stage-4-live.txt); this test only
confirms that the real client returns JSON the validators accept.
"""

from __future__ import annotations

import pytest

from app.core.carc import category_for
from app.core.config import get_settings
from app.llm.client import LLM, OpenAICompatibleClient
from app.llm.free_text import map_free_text
from tests.test_llm import CANDIDATES

pytestmark = pytest.mark.live


def test_real_model_maps_a_free_text_reason_to_a_candidate():
    if not (get_settings().llm_api_key and get_settings().llm_model):
        pytest.skip("LLM_API_KEY / LLM_MODEL not set")
    llm = LLM(OpenAICompatibleClient())
    out = map_free_text(llm, "The service required an authorization that was not obtained before it was rendered.",
                        CANDIDATES)
    assert out.status == "ok"
    assert out.code in {"197", "15"}                       # both are authorization codes
    assert out.category == category_for(out.code)
