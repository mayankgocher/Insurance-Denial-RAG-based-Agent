"""
FastAPI app (CLAUDE.md §12, stage 5).

    uvicorn app.api.main:app --port 8000

Start-up loads the two retrieval models and opens the Chroma index once
(a few seconds on CPU); every request reuses them. The LLM client is built
from `.env`; without a key the API still answers, and the LLM steps fall
back (extraction -> review, explanation -> fallback text, no letter).

Endpoints:
    GET  /health
    GET  /patients                      patients with payer and procedure families with history
    GET  /claims/{claim_id}             one stored claim, with the raw 835/837
    GET  /claims?payer=&carc=&cpt=&denied=&limit=
    POST /analysis/claim                {"claim_id"} or {"edi_835", "edi_837"} -> full analysis
    POST /analysis/build                a build spec (patient, payer, CPT, CARC, extras) -> build, then analyse
    POST /analysis/free-text            payer, CPT, free-text reason -> CARC (constrained LLM) -> build, analyse
    POST /analysis/appeal-letter        like /analysis/claim or /build; drafts a letter also for review cases
    POST /batch/triage                  {"claim_ids": [...]} or {"sample": 100} -> ranked clusters + manager summary
    GET  /stats/recovery?payer=&carc=&cpt=
    GET  /examples                      curated example cases (data/examples.json)

`create_app(services=..., session_factory=...)` lets the tests inject a fake
retriever, a scripted LLM client and a temporary database.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.analysis.pipeline import Analysis, Services, UnavailableClient, analyze
from app.batch.service import DEFAULT_SAMPLE_SEED, outcome_json, run_batch, sample_ids
from app.batch.triage import MIN_BATCH
from app.core.carc import normalize_code
from app.core.claim_builder import NEW_PATIENT, BuildSpec, build_claim
from app.core.config import get_settings
from app.core.enums import ProcedureFamily
from app.core.payers import payer_key
from app.core.procedures import CONSERVATIVE_CARE_CPTS, DIAGNOSIS_FAMILIES
from app.db import queries
from app.db.extract import claim_row, orm_to_row
from app.db.models import Claim
from app.db.session import make_engine, make_session_factory
from app.llm.client import LLM, LLMError, OpenAICompatibleClient
from app.llm.free_text import map_free_text
from app.stats.recovery import recovery_estimate

EXAMPLES_PATH = Path("data/examples.json")
# Evaluation-only fields of data/examples.json (they come from ground truth); never served.
EXAMPLE_EVAL_FIELDS = {"expected_verdict", "candidates", "candidate_ids", "based_on_paid_claim"}


# ── request bodies ───────────────────────────────────────────────────────

class ClaimInput(BaseModel):
    """A stored claim by id, or a raw 835 + 837 pair."""

    claim_id: Optional[str] = None
    edi_835: Optional[Dict[str, Any]] = None
    edi_837: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def _one_of(self):
        if bool(self.claim_id) == bool(self.edi_835 and self.edi_837):
            raise ValueError("give either claim_id, or both edi_835 and edi_837")
        return self


class FreeTextInput(BaseModel):
    payer: str
    cpt: str
    text: str = Field(min_length=3)
    patient_id: str = NEW_PATIENT


class BatchInput(BaseModel):
    """Stored claim ids, or a random sample of stored denials (fixed seed, so a demo batch is repeatable)."""

    claim_ids: Optional[List[str]] = None
    sample: Optional[int] = Field(default=None, ge=MIN_BATCH, le=1000)
    seed: int = DEFAULT_SAMPLE_SEED

    @model_validator(mode="after")
    def _one_of(self):
        if (self.claim_ids is None) == (self.sample is None):
            raise ValueError("give either claim_ids or sample")
        return self


class LetterInput(BaseModel):
    """Draft a letter: a stored/raw claim, or a build spec. Review cases get a 'verify before sending' letter."""

    claim: Optional[ClaimInput] = None
    build: Optional[BuildSpec] = None

    @model_validator(mode="after")
    def _one_of(self):
        if (self.claim is None) == (self.build is None):
            raise ValueError("give either claim or build")
        return self


# ── app ──────────────────────────────────────────────────────────────────

def load_services() -> Services:
    """The real retriever and LLM client (slow: loads two models)."""
    from app.retrieval.index import open_client
    from app.retrieval.models import CrossEncoderReranker, SentenceTransformerEmbedder
    from app.retrieval.search import Retriever

    s = get_settings()
    retriever = Retriever(open_client(s.chroma_dir), SentenceTransformerEmbedder(s.embedding_model),
                          CrossEncoderReranker(s.reranker_model))
    try:
        client = OpenAICompatibleClient(s)
    except LLMError as exc:
        client = UnavailableClient(str(exc))
    return Services(retriever, client)


def create_app(services: Optional[Services] = None,
               session_factory: Optional[async_sessionmaker] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = None
        if session_factory is None:
            engine = make_engine()
            app.state.session_factory = make_session_factory(engine)
        else:
            app.state.session_factory = session_factory
        app.state.services = services or await asyncio.to_thread(load_services)
        yield
        if engine is not None:
            await engine.dispose()

    app = FastAPI(title="Healthcare claim denial analysis", version="0.6", lifespan=lifespan)

    async def get_session(request: Request):
        async with request.app.state.session_factory() as session:
            yield session

    def get_services(request: Request) -> Services:
        return request.app.state.services

    # ── helpers ──

    async def row_for(session: AsyncSession, body: ClaimInput) -> Dict[str, Any]:
        if body.claim_id:
            claim = await queries.get_claim(session, body.claim_id)
            if claim is None:
                raise HTTPException(404, f"claim {body.claim_id} not found")
            return orm_to_row(claim)
        try:
            return claim_row(body.edi_835, body.edi_837)
        except ValidationError as exc:
            raise HTTPException(422, f"invalid 835/837: {exc.errors()[:3]}")

    async def built_row(session: AsyncSession, spec: BuildSpec) -> tuple:
        patient = None
        if spec.patient_id.strip().lower() != NEW_PATIENT:
            patient = await queries.load_patient_context(session, spec.patient_id)
        try:
            built = build_claim(spec, patient)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return claim_row(built.edi_835, built.edi_837), built.notes

    def respond(analysis: Analysis, **extra) -> Dict[str, Any]:
        return {**analysis.to_json(), **extra}

    # ── endpoints ──

    @app.get("/health")
    async def health(request: Request, session: AsyncSession = Depends(get_session)):
        services = get_services(request)
        n = (await session.execute(select(Claim.claim_id).limit(1))).first()
        return {"status": "ok", "database": "ok" if n else "empty",
                "llm": "unavailable" if isinstance(services.chat_client, UnavailableClient) else "configured"}

    @app.get("/patients")
    async def patients(session: AsyncSession = Depends(get_session)):
        rows = (await session.execute(select(Claim.subscriber_id, Claim.payer, Claim.cpt,
                                             Claim.principal_diagnosis))).all()
        out: Dict[str, Dict[str, Any]] = {}
        for sub, payer, cpt, dx in rows:
            p = out.setdefault(sub, {"patient_id": sub, "payer": payer, "history": set()})
            if cpt in CONSERVATIVE_CARE_CPTS:
                for family, codes in DIAGNOSIS_FAMILIES.items():
                    if dx in codes:
                        p["history"].add(ProcedureFamily(family).value)
        result = []
        for p in sorted(out.values(), key=lambda p: p["patient_id"]):
            history = sorted(p["history"])
            result.append({"patient_id": p["patient_id"], "payer": p["payer"], "history": history,
                           "label": f"{p['patient_id']} · {p['payer']} · "
                                    f"{', '.join(history) if history else 'no conservative-care history'}"})
        return result

    @app.get("/claims/{claim_id}")
    async def get_claim(claim_id: str, session: AsyncSession = Depends(get_session)):
        claim = await queries.get_claim(session, claim_id)
        if claim is None:
            raise HTTPException(404, f"claim {claim_id} not found")
        return orm_to_row(claim)

    @app.get("/claims")
    async def list_claims(payer: Optional[str] = None, carc: Optional[str] = None, cpt: Optional[str] = None,
                          denied: Optional[bool] = None, limit: int = Query(100, ge=1, le=1000),
                          session: AsyncSession = Depends(get_session)):
        claims = await queries.find_claims(session, payer=payer, carc=carc, cpt=cpt, denied=denied, limit=limit)
        return [{k: v for k, v in orm_to_row(c).items() if k not in ("raw_835", "raw_837")} for c in claims]

    @app.post("/analysis/claim")
    async def analysis_claim(body: ClaimInput, request: Request, session: AsyncSession = Depends(get_session)):
        row = await row_for(session, body)
        return respond(await analyze(session, row, get_services(request)))

    @app.post("/analysis/build")
    async def analysis_build(spec: BuildSpec, request: Request, session: AsyncSession = Depends(get_session)):
        row, notes = await built_row(session, spec)
        return respond(await analyze(session, row, get_services(request)), build_notes=notes)

    @app.post("/analysis/free-text")
    async def analysis_free_text(body: FreeTextInput, request: Request,
                                 session: AsyncSession = Depends(get_session)):
        services = get_services(request)
        candidates = await asyncio.to_thread(services.retriever.search_codes, body.text, 5)
        llm = LLM(services.chat_client)
        mapping = await asyncio.to_thread(map_free_text, llm, body.text, candidates)
        mapped = {"text": body.text, "code": mapping.code, "category": mapping.category.value,
                  "reason": mapping.reason, "status": mapping.status,
                  "candidates": [{"code": c, "description": d} for c, d, _ in candidates],
                  "tokens": llm.total_tokens}
        if mapping.code is None:
            return {"mapping": mapped, "analysis": None,
                    "note": "No candidate code fits the text: category 'other', needs human review."}
        spec = BuildSpec(patient_id=body.patient_id, payer=body.payer, cpt=body.cpt, carc=mapping.code)
        row, notes = await built_row(session, spec)
        return {"mapping": mapped, "analysis": respond(await analyze(session, row, services), build_notes=notes)}

    @app.post("/analysis/appeal-letter")
    async def analysis_letter(body: LetterInput, request: Request, session: AsyncSession = Depends(get_session)):
        notes: List[str] = []
        if body.claim is not None:
            row = await row_for(session, body.claim)
        else:
            row, notes = await built_row(session, body.build)
        analysis = await analyze(session, row, get_services(request), letter_on_request=True)
        return respond(analysis, build_notes=notes)

    @app.post("/batch/triage")
    async def batch_triage(body: BatchInput, request: Request, session: AsyncSession = Depends(get_session)):
        ids = body.claim_ids if body.claim_ids is not None else await sample_ids(session, body.sample, body.seed)
        try:
            outcome = await run_batch(session, ids, get_services(request).chat_client)
        except KeyError as exc:
            raise HTTPException(404, f"claims not found: {exc.args[0][:10]}")
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return outcome_json(outcome)

    @app.get("/stats/recovery")
    async def stats_recovery(carc: str, payer: Optional[str] = None, cpt: Optional[str] = None,
                             session: AsyncSession = Depends(get_session)):
        key = payer_key(payer) if payer else None
        if payer and key is None:
            raise HTTPException(422, f"unknown payer {payer!r}")
        est = await recovery_estimate(session, payer=key.value if key else None, carc=normalize_code(carc), cpt=cpt)
        return {"label": est.label, "level": est.level.value, "recovered": est.recovered, "finished": est.finished,
                "percent": est.percent, "small_sample": est.small_sample,
                "levels_tried": [list(t) for t in est.levels_tried]}

    @app.get("/examples")
    async def examples():
        if not EXAMPLES_PATH.exists():
            return []
        data = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
        return [{k: v for k, v in ex.items() if k not in EXAMPLE_EVAL_FIELDS} for ex in data]

    return app


app = create_app()
