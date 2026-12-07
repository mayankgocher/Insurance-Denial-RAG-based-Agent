"""
Redaction before every LLM call (CLAUDE.md §10).

The model never needs to know who the patient is: it reads policy text and
numbers that code computed. In production the subscriber ID, the patient's
name and the provider NPIs would be PHI sent to a third party, so they are
replaced with placeholders before anything leaves the process:

    subscriber ID      -> {{MEMBER_ID}}
    patient name       -> {{PATIENT_NAME}}   (full name, then each part)
    rendering NPI      -> {{PROVIDER_NPI}}
    billing NPI        -> {{BILLING_NPI}}

The appeal letter is written with the placeholders and filled back in by
`restore` after generation, in code.

Matching rules:
  - IDs and NPIs: exact substring (they are digit/letter codes).
  - The full name: case-insensitive.
  - A single name part ("Smith"): case-sensitive and whole-word only, so a
    patient called "Will" does not turn every "will" in a policy into a
    placeholder.

`assert_clean` runs after `redact` on every message (client.LLM.call) and
raises if anything is left, so a new prompt that forgets an identifier
fails loudly instead of leaking it.
"""

from __future__ import annotations

import re
from typing import Any, List, Mapping, Optional, Tuple

PATIENT_NAME = "{{PATIENT_NAME}}"
MEMBER_ID = "{{MEMBER_ID}}"
PROVIDER_NPI = "{{PROVIDER_NPI}}"
BILLING_NPI = "{{BILLING_NPI}}"


class RedactionError(RuntimeError):
    """An identifier survived redaction. The call is not made."""


class Redactor:
    def __init__(self, *, member_id: Optional[str] = None, first_name: Optional[str] = None,
                 last_name: Optional[str] = None, rendering_npi: Optional[str] = None,
                 billing_npi: Optional[str] = None) -> None:
        def clean(v: Optional[str]) -> Optional[str]:
            v = " ".join(str(v).split()) if v is not None else ""
            return v or None

        self.member_id, self.rendering_npi, self.billing_npi = clean(member_id), clean(rendering_npi), clean(billing_npi)
        self.first, self.last = clean(first_name), clean(last_name)
        self.full_name = " ".join(p for p in (self.first, self.last) if p) or None

        # (pattern, placeholder), applied in this order: longest / most specific first.
        rules: List[Tuple[re.Pattern, str]] = []
        for value, placeholder in ((self.member_id, MEMBER_ID), (self.rendering_npi, PROVIDER_NPI),
                                   (self.billing_npi, BILLING_NPI)):
            if value:
                rules.append((re.compile(re.escape(value)), placeholder))
        if self.full_name and self.first and self.last:
            rules.append((re.compile(r"\b" + r"\s+".join(map(re.escape, self.full_name.split())) + r"\b",
                                     re.IGNORECASE), PATIENT_NAME))
        for part in (self.first, self.last):
            if part:
                rules.append((re.compile(r"\b" + re.escape(part) + r"\b"), PATIENT_NAME))
        self._rules = rules

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "Redactor":
        """From a claim row (db/extract.py column names)."""
        return cls(member_id=row.get("subscriber_id"), first_name=row.get("patient_first"),
                   last_name=row.get("patient_last"), rendering_npi=row.get("rendering_npi"),
                   billing_npi=row.get("billing_npi"))

    @classmethod
    def empty(cls) -> "Redactor":
        """For calls that carry no claim (e.g. mapping a free-text denial reason)."""
        return cls()

    def redact(self, text: str) -> str:
        for pattern, placeholder in self._rules:
            text = pattern.sub(placeholder, text)
        return text

    def assert_clean(self, text: str) -> None:
        for pattern, placeholder in self._rules:
            if pattern.search(text):
                raise RedactionError(f"an identifier ({placeholder}) is still present after redaction")

    def restore(self, text: str) -> str:
        """Put the real values back (appeal letter). A placeholder without a value stays visible."""
        for placeholder, value in ((MEMBER_ID, self.member_id), (PROVIDER_NPI, self.rendering_npi),
                                   (BILLING_NPI, self.billing_npi), (PATIENT_NAME, self.full_name)):
            if value:
                text = text.replace(placeholder, value)
        return text
