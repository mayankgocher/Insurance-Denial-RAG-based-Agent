"""
CARC table: denial reason code -> category and official description.

Built from `corpus/carc_denial_categories.json` (CLAUDE.md §6.2).

Two fields in that file have very different standing:
- `description` is the official X12 wording. It may be shown and cited as
  "CARC code list".
- `note` was written by an AI while the JSON was being built. It is kept only
  as `internal_note`, an internal hint. It must never be cited or shown as a
  source, which is why it is not part of `citable_text()`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

from app.core.config import get_settings
from app.core.enums import DenialCategory

CARC_FILE_NAME = "carc_denial_categories.json"

# JSON category name -> our enum. Two names differ; the rest are the
# lowercase of the same word.
_JSON_CATEGORY_MAP: Dict[str, DenialCategory] = {
    "CODING": DenialCategory.CODING_ERROR,
    "COVERAGE_TERMINATED": DenialCategory.PATIENT_ELIGIBILITY,
    "TIMELY_FILING": DenialCategory.TIMELY_FILING,
    "PRIOR_AUTH": DenialCategory.PRIOR_AUTH,
    "MEDICAL_NECESSITY": DenialCategory.MEDICAL_NECESSITY,
    "MISSING_INFORMATION": DenialCategory.MISSING_INFORMATION,
    "DUPLICATE": DenialCategory.DUPLICATE,
    "NON_COVERED": DenialCategory.NON_COVERED,
    "OTHER": DenialCategory.OTHER,
}

# The JSON files these under OTHER, but they are contract/fee-schedule
# adjustments. Routing them to `contractual` sends retrieval to the
# fee-schedule sections of the manuals instead of the generic appeal text.
CONTRACTUAL_OVERRIDES = frozenset({"41", "42", "45", "131", "139", "147", "222", "271", "281", "308", "A2"})


@dataclass(frozen=True)
class CarcEntry:
    code: str
    category: DenialCategory
    description: str                 # official X12 wording, citable
    internal_note: Optional[str]     # AI-written hint, NEVER cite or display

    def citable_text(self) -> str:
        """The text that may go into LLM context and the UI, cited as 'CARC code list'."""
        return f"CARC {self.code}: {self.description}"


def normalize_code(code: str) -> str:
    """'  029 ' -> '29', 'a2' -> 'A2'. Payers and humans format codes inconsistently."""
    code = (code or "").strip().upper()
    if code.isdigit():
        code = code.lstrip("0") or "0"
    return code


def _load(path: Path) -> Dict[str, CarcEntry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    table: Dict[str, CarcEntry] = {}
    for code, entry in raw.items():
        code = normalize_code(code)
        json_category = entry["category"]
        if json_category not in _JSON_CATEGORY_MAP:
            # Fail loudly: a silent fallback would hide a corpus change.
            raise ValueError(f"CARC {code}: unknown category {json_category!r} in {path.name}")
        category = _JSON_CATEGORY_MAP[json_category]
        if code in CONTRACTUAL_OVERRIDES:
            category = DenialCategory.CONTRACTUAL
        table[code] = CarcEntry(code, category, entry["description"], entry.get("note"))
    return table


@lru_cache
def carc_table() -> Dict[str, CarcEntry]:
    """All CARC codes, loaded once from the corpus directory."""
    return _load(Path(get_settings().corpus_dir) / CARC_FILE_NAME)


def get_carc(code: str) -> Optional[CarcEntry]:
    return carc_table().get(normalize_code(code))


def category_for(code: str) -> DenialCategory:
    """CARC code -> denial category. Unknown codes -> OTHER, so nothing falls through."""
    entry = get_carc(code)
    return entry.category if entry else DenialCategory.OTHER
