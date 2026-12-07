"""
Asking for JSON and validating it (CLAUDE.md §10.1: "on validation failure
retry once, then fall back").

    obj, errors = ask_json(llm, "stage1", messages, redactor, FilingExtraction)

1. Call the model (JSON mode, temperature 0 by default).
2. Parse the reply and validate it with the Pydantic model, plus an optional
   extra check (`validate`, e.g. "the code must be one of the candidates").
3. If that fails, send ONE follow-up that quotes the error and asks for a
   corrected reply. If the second reply fails too, return None.

The caller decides what None means (Stage 1: needs_human_review; Stage 2: a
plain fallback explanation). Every error message is returned so it can be
logged and shown, never swallowed.
"""

from __future__ import annotations

import json
import re
from typing import Callable, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.llm.client import LLM, Messages
from app.llm.redact import Redactor

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_json_object(text: str) -> dict:
    """The reply as a dict. Tolerates a ```json fence; anything else that is not one JSON object fails."""
    data = json.loads(_FENCE.sub("", text.strip()))
    if not isinstance(data, dict):
        raise ValueError("the reply must be one JSON object")
    return data


def ask_json(llm: LLM, purpose: str, messages: Messages, redactor: Redactor, model: Type[T], *,
             validate: Optional[Callable[[T], None]] = None, temperature: float = 0.0) -> Tuple[Optional[T], List[str]]:
    errors: List[str] = []
    convo = list(messages)
    for attempt in (1, 2):
        reply = llm.call(f"{purpose} (attempt {attempt})", convo, redactor, temperature=temperature, json_mode=True)
        try:
            obj = model.model_validate(parse_json_object(reply))
            if validate:
                validate(obj)
            return obj, errors
        except (ValueError, ValidationError) as exc:      # json.JSONDecodeError is a ValueError
            error = _short_error(exc)
            errors.append(f"attempt {attempt}: {error}")
            convo = convo + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"That reply was not valid: {error}\n"
                                            "Reply again with one JSON object only, following the schema exactly."},
            ]
    return None, errors


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or '(root)'}: {e['msg']}" for e in exc.errors()[:5])
    return str(exc)[:300]
