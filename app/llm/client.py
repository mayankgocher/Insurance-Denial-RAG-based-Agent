"""
The LLM client (CLAUDE.md §10).

One small wrapper around any OpenAI-compatible chat endpoint (the user has a
Groq key; the base URL, key and model come from `.env`).

Layers, from the outside in:

    LLM.call(purpose, messages, redactor, ...)    every pipeline step calls this
      1. redacts every message and refuses to send if an identifier is left
      2. sends it through a ChatClient (the real one, or a fake in tests)
      3. records the call (redacted prompt, response, tokens, latency) so the
         smoke script and later the evaluation can show exactly what was sent

    OpenAICompatibleClient.complete(...)           the real ChatClient
      - retries ONLY on rate-limit, timeout and connection errors (tenacity).
        Auth errors, bad requests and invalid JSON are not retried here: a
        retry cannot fix them, and retrying an auth error just hides it.
      - the openai SDK's own retries are turned off (max_retries=0), so there
        is exactly one retry policy and it is the one written here.

The API key lives only inside the SDK client object. It is never part of a
recorded call, a log line or an exception message we build.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol

import openai
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import Settings, get_settings
from app.llm.redact import Redactor

Messages = List[Dict[str, str]]

# Errors worth retrying: the request was fine, the service was busy or unreachable.
TRANSIENT_ERRORS = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)
MAX_ATTEMPTS = 6
REQUEST_TIMEOUT_S = 120.0
MAX_OUTPUT_TOKENS = 4096


class LLMError(RuntimeError):
    """The model could not be reached, or refused, after the allowed retries."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1


class ChatClient(Protocol):
    def complete(self, messages: Messages, *, temperature: float, json_mode: bool) -> LLMResponse: ...


class OpenAICompatibleClient:
    """The real client. `wait` is injectable so tests can retry without sleeping."""

    def __init__(self, settings: Optional[Settings] = None, *, sdk_client=None,
                 wait=wait_exponential(multiplier=2, min=2, max=60), max_attempts: int = MAX_ATTEMPTS) -> None:
        s = settings or get_settings()
        if sdk_client is None and not (s.llm_api_key and s.llm_model):
            raise LLMError("LLM_API_KEY and LLM_MODEL must be set in .env")
        self.model = s.llm_model
        self._sdk = sdk_client or openai.OpenAI(api_key=s.llm_api_key, base_url=s.llm_base_url,
                                                timeout=REQUEST_TIMEOUT_S, max_retries=0)
        self._wait = wait
        self._max_attempts = max_attempts

    def complete(self, messages: Messages, *, temperature: float, json_mode: bool) -> LLMResponse:
        kwargs = dict(model=self.model, messages=messages, temperature=temperature,
                      max_tokens=MAX_OUTPUT_TOKENS)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        retrying = Retrying(retry=retry_if_exception_type(TRANSIENT_ERRORS), wait=self._wait,
                            stop=stop_after_attempt(self._max_attempts), reraise=True)
        start = time.perf_counter()
        attempts = 0
        try:
            for attempt in retrying:
                with attempt:
                    attempts = attempt.retry_state.attempt_number
                    reply = self._sdk.chat.completions.create(**kwargs)
        except TRANSIENT_ERRORS as exc:
            raise LLMError(f"LLM unavailable after {attempts} attempts: {type(exc).__name__}") from None
        except openai.APIStatusError as exc:
            # Auth / bad request / not found: not retried. Only the status and type are reported.
            raise LLMError(f"LLM request rejected: {type(exc).__name__} (HTTP {exc.status_code})") from None
        usage = reply.usage
        return LLMResponse(
            text=reply.choices[0].message.content or "",
            model=reply.model or self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.perf_counter() - start,
            attempts=attempts,
        )


@dataclass
class CallRecord:
    """One LLM call as it was sent (already redacted) and answered."""

    purpose: str
    messages: Messages
    response: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    attempts: int
    error: Optional[str] = None


@dataclass
class LLM:
    """
    What the pipeline uses. Redaction happens here, on every call, so no step
    can forget it.
    """

    client: ChatClient
    records: List[CallRecord] = field(default_factory=list)
    on_record: Optional[Callable[[CallRecord], None]] = None

    def call(self, purpose: str, messages: Messages, redactor: Redactor, *, temperature: float = 0.0,
             json_mode: bool = True) -> str:
        safe = [{"role": m["role"], "content": redactor.redact(m["content"])} for m in messages]
        for m in safe:
            redactor.assert_clean(m["content"])           # belt and braces: never send an identifier
        try:
            reply = self.client.complete(safe, temperature=temperature, json_mode=json_mode)
        except LLMError as exc:
            self._record(CallRecord(purpose, safe, "", 0, 0, 0.0, 0, error=str(exc)))
            raise
        self._record(CallRecord(purpose, safe, reply.text, reply.prompt_tokens, reply.completion_tokens,
                                reply.latency_s, reply.attempts))
        return reply.text

    def _record(self, record: CallRecord) -> None:
        self.records.append(record)
        if self.on_record:
            self.on_record(record)

    @property
    def total_tokens(self) -> int:
        return sum(r.prompt_tokens + r.completion_tokens for r in self.records)
