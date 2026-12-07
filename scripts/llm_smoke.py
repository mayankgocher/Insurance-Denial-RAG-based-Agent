"""
Live smoke test of the LLM layer (CLAUDE.md §14 stage 4).

    python -m scripts.llm_smoke --out logs/stage-4-live.txt

For every example case in data/examples.json, run the steps that exist so
far, against the real model in `.env`:

    facts (checks) -> retrieval -> Stage 1 extraction -> verdict (code)
    -> recovery statistics (code) -> Stage 2 explanation -> appeal letter
       (probable_payer_error; plus one review case "on request")

then three free-text denial reasons through the code-mapping path.

The log gets every LLM call exactly as sent (already redacted) and the raw
response, with tokens and latency, followed by what code made of it. The
appeal letter is shown with its placeholders (the restored version holds
the identifiers). The API key is never printed; at the end the script
checks the log file does not contain it.

This is a smoke test, not the evaluation: verdict agreement on a sample of
generated denials is stage 5. The expected verdict is shown only for the
reader (it comes from data/examples.json, evaluation data).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import List

from app.checks.runner import decide, gather_facts
from app.core.config import get_settings
from app.core.enums import Verdict
from app.db.session import make_engine, make_session_factory
from app.llm.appeal import draft_appeal
from app.llm.client import LLM, CallRecord, OpenAICompatibleClient
from app.llm.explanation import explain
from app.llm.extraction import extract_rules
from app.llm.free_text import map_free_text
from app.llm.redact import Redactor
from app.retrieval.index import open_client
from app.retrieval.models import CrossEncoderReranker, SentenceTransformerEmbedder
from app.retrieval.search import RetrievalRequest, Retriever
from app.stats.recovery import recovery_estimate
from scripts.inspect_retrieval import example_row

RULE, THIN = "=" * 100, "-" * 100
REVIEW_LETTER_ON_REQUEST = "uhc_necessity"      # one review case gets a letter "on request" (the UI button)
FREE_TEXT = [
    "The claim was received after the filing deadline for this plan.",
    "Services were rendered without obtaining the required prior authorization.",
    "This claim duplicates a claim previously processed for the same service and date.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/stage-4-live.txt")
    parser.add_argument("--examples", default="data/examples.json")
    parser.add_argument("--only", nargs="*", help="run only these example ids (and skip the free-text part)")
    args = parser.parse_args()
    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as fh:
        def emit(text: str = "") -> None:
            fh.write(text + "\n")
            fh.flush()

        asyncio.run(run(Path(args.examples), emit, args.only))

    key = get_settings().llm_api_key
    leaked = bool(key) and key in out_path.read_text(encoding="utf-8")
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\nAPI key check: the key is {'PRESENT - DO NOT COMMIT' if leaked else 'not present'} in this log.\n")
    print(f"wrote {out_path}; API key in log: {leaked}")
    sys.exit(1 if leaked else 0)


def log_call(emit, r: CallRecord) -> None:
    emit(f"\n  ┌─ LLM call: {r.purpose} | prompt {r.prompt_tokens} + completion {r.completion_tokens} tokens | "
         f"{r.latency_s:.1f} s | attempts {r.attempts}" + (f" | ERROR {r.error}" if r.error else ""))
    for m in r.messages:
        emit(f"  │ [{m['role']}]")
        for line in m["content"].splitlines():
            emit(f"  │   {line}")
    emit("  │ [response]")
    for line in (r.response or "(none)").splitlines():
        emit(f"  │   {line}")
    emit("  └─")


async def run(examples_path: Path, emit, only=None) -> None:
    s = get_settings()
    examples = json.loads(examples_path.read_text(encoding="utf-8"))
    if only:
        examples = [e for e in examples if e["id"] in only]
    llm = LLM(OpenAICompatibleClient(s), on_record=lambda r: log_call(emit, r))
    t = time.time()
    retriever = Retriever(open_client(s.chroma_dir), SentenceTransformerEmbedder(s.embedding_model),
                          CrossEncoderReranker(s.reranker_model))
    emit("Stage 4 live smoke test: the LLM layer on every example case")
    emit(f"Model: {s.llm_model} at {s.llm_base_url}  (key from .env, not shown)")
    emit(f"Retrieval models loaded in {time.time() - t:.1f} s")
    emit("Every prompt below is shown exactly as sent, after redaction.")

    summary: List[tuple] = []
    engine = make_engine()
    try:
        async with make_session_factory(engine)() as session:
            for n, ex in enumerate(examples, start=1):
                calls_before = len(llm.records)
                t0 = time.time()
                row = await example_row(session, ex)
                emit(f"\n{RULE}\nEXAMPLE {n}: {ex['id']} — {ex['title']}\n{RULE}")
                emit(f"claim {row['claim_id']} | payer {row['payer']} | CPT {row['cpt']} | CARC {row['carc']} | "
                     f"RARCs {row.get('rarcs') or '-'}")
                redactor = Redactor.from_row(row)
                request = RetrievalRequest.from_row(row)
                facts = await gather_facts(session, row)
                retrieval = retriever.retrieve(request)
                emit(f"retrieval: " + " / ".join(f"{t.task.doc_type.value}:{t.status}:{len(t.kept)}"
                                                 for t in retrieval.tasks))

                emit(f"\n-- Stage 1: extraction ({request.category.value})")
                extraction = extract_rules(llm, request, retrieval, redactor)
                emit(f"\n  result: {extraction.describe()}")
                emit(f"  rules for the check: {extraction.rules}")

                verdict = decide(facts, extraction.rules)
                emit(f"\n-- Verdict (code): {verdict.line}")
                emit(f"   expected (examples.json, evaluation only): {ex.get('expected_verdict')}")

                stats = await recovery_estimate(session, payer=row["payer"], carc=row["carc"], cpt=row["cpt"],
                                                exclude_claim_id=row["claim_id"])
                emit(f"-- Statistics (code): {stats.label}")

                emit("\n-- Stage 2: explanation")
                expl = explain(llm, verdict=verdict, facts=facts, extraction=extraction, stats_sentence=stats.sentence,
                               retrieval=retrieval, request=request, redactor=redactor)
                emit(f"\n  status: {expl.status}; invalid citations removed: {expl.removed_citations or 'none'}; "
                     f"numbers not found in the input: {expl.unsupported_numbers or 'none'}")
                emit("  explanation (after citation check):")
                for line in expl.text.splitlines():
                    emit(f"    {line}")
                emit("  actions (code first, then model):")
                for a in expl.actions:
                    emit(f"    - {a}")

                letter_status = "-"
                on_request = ex["id"] == REVIEW_LETTER_ON_REQUEST and verdict.verdict == Verdict.NEEDS_HUMAN_REVIEW
                if verdict.verdict == Verdict.PROBABLE_PAYER_ERROR or on_request:
                    emit(f"\n-- Appeal letter{' (on request, review case)' if on_request else ''}")
                    letter = draft_appeal(llm, row=row, verdict=verdict, facts=facts, extraction=extraction,
                                          retrieval=retrieval, request=request, redactor=redactor,
                                          on_request=on_request)
                    if letter is None:
                        letter_status = "failed"
                        emit("  no valid letter after one retry")
                    else:
                        letter_status = "ok" + (" (verify)" if letter.verify_before_sending else "")
                        emit(f"  kind: {letter.kind}; cites {letter.cited_source_ids}; [S#] markers removed: "
                             f"{len(letter.removed_citations)}; numbers not in input: "
                             f"{letter.unsupported_numbers or 'none'}")
                        emit("  letter (shown with placeholders; the real values are filled in by code):")
                        for line in redactor.redact(letter.text).splitlines():
                            emit(f"    {line}")
                else:
                    emit(f"\n-- Appeal letter: not generated for {verdict.verdict.value}")

                recs = llm.records[calls_before:]
                tokens = sum(r.prompt_tokens + r.completion_tokens for r in recs)
                summary.append((ex["id"], request.category.value, extraction.status, verdict.verdict.value,
                                ex.get("expected_verdict"), expl.status, letter_status, len(recs), tokens,
                                time.time() - t0))
    finally:
        await engine.dispose()

    emit(f"\n{RULE}\nFREE-TEXT DENIAL REASONS (codes collection -> model picks a candidate)\n{RULE}")
    free = []
    for text in ([] if only else FREE_TEXT):
        cands = retriever.search_codes(text, k=5)
        mapping = map_free_text(llm, text, cands)
        emit(f"\n  text: {text}")
        emit(f"  candidates: {', '.join(c for c, _, _ in cands)}")
        emit(f"  chosen: {mapping.code or 'none'} -> category {mapping.category.value} ({mapping.status}); "
             f"{mapping.reason}")
        free.append((text, mapping.code, mapping.category.value, mapping.status))

    emit(f"\n{RULE}\nSUMMARY\n{RULE}")
    emit(f"{'example':28} {'category':20} {'stage 1':14} {'verdict':22} {'expected':22} {'stage 2':9} "
         f"{'letter':12} calls tokens   time")
    agree = 0
    for ex_id, cat, st1, verdict, expected, st2, letter, calls, tokens, el in summary:
        agree += verdict == expected
        emit(f"{ex_id:28} {cat:20} {st1:14} {verdict:22} {str(expected):22} {st2:9} {letter:12} "
             f"{calls:5} {tokens:6} {el:6.1f}s")
    emit(f"\nVerdict matches the expected verdict: {agree} of {len(summary)}")
    for text, code, cat, status in free:
        emit(f"free text: {text!r} -> {code or 'none'} ({cat}, {status})")
    emit(f"\nLLM calls: {len(llm.records)}; tokens: {llm.total_tokens} "
         f"(prompt {sum(r.prompt_tokens for r in llm.records)}, "
         f"completion {sum(r.completion_tokens for r in llm.records)}); "
         f"calls that needed retries: {sum(r.attempts > 1 for r in llm.records)}; "
         f"failed calls: {sum(bool(r.error) for r in llm.records)}")


if __name__ == "__main__":
    main()
