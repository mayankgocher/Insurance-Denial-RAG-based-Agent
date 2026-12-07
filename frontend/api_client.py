"""
The frontend's only way to reach the backend: plain HTTP calls to the
FastAPI app (API_BASE_URL from .env, default http://localhost:8000).

Errors become `ApiError` with the API's own message, so a page can show it
instead of a traceback.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import httpx

from app.core.config import get_settings

TIMEOUT_S = 180.0          # an analysis with a letter takes 6-35 s; leave room for slow LLM replies


class ApiError(Exception):
    pass


def base_url() -> str:
    return (os.environ.get("API_BASE_URL") or get_settings().api_base_url).rstrip("/")


def _check(r: httpx.Response) -> Any:
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(f"API error {r.status_code}: {detail}")
    return r.json()


def get(path: str, params: Optional[Dict[str, Any]] = None) -> Any:
    try:
        return _check(httpx.get(base_url() + path, params=params, timeout=TIMEOUT_S))
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {base_url()}: {exc}") from exc


def post(path: str, body: Dict[str, Any]) -> Any:
    try:
        return _check(httpx.post(base_url() + path, json=body, timeout=TIMEOUT_S))
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {base_url()}: {exc}") from exc
