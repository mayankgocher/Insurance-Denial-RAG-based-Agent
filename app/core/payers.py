"""
Payer key mapping (CLAUDE.md §6.5): payer name as written on the claim -> key.

The key is what retrieval filters on and what the database stores, so
"UnitedHealthcare" on a claim finds documents tagged UHC.
"""

from __future__ import annotations

from typing import Dict, Optional

from app.core.enums import Payer

PAYER_NAME_TO_KEY: Dict[str, Payer] = {
    "Aetna": Payer.AETNA,
    "Cigna": Payer.CIGNA,
    "UnitedHealthcare": Payer.UHC,
    "Medicare Part B": Payer.MEDICARE,
}

PAYER_KEY_TO_NAME: Dict[Payer, str] = {v: k for k, v in PAYER_NAME_TO_KEY.items()}

# Case-insensitive lookup, so "AETNA" or "aetna" from an uploaded file still works.
_LOWER = {name.lower(): key for name, key in PAYER_NAME_TO_KEY.items()}


def payer_key(name: Optional[str]) -> Optional[Payer]:
    """Payer name -> key. Returns None for payers outside the corpus (we abstain on those)."""
    if not name:
        return None
    name = name.strip()
    if name.upper() in Payer.__members__ and name.upper() != "ALL":
        return Payer(name.upper())          # already a key, e.g. "UHC"
    return _LOWER.get(name.lower())
