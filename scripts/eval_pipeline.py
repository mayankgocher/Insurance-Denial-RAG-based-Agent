"""
Stage 5 evaluation: the full pipeline (§8 steps 1-8) with the real models
and the real LLM, on

  A. every example case in data/examples.json, and
  B. a random sample of 40 generated denials (fixed seed),

reporting verdict agreement with ground truth per category, latency and
token usage, and every disagreement with its reason.

    python -m scripts.eval_pipeline --out logs/stage-5-eval.txt
    python -m scripts.eval_pipeline --examples-only --out logs/stage-5-quote-fix-examples.txt

EVALUATION ONLY: ground truth (data/synthetic_claims.json, and the expected
verdicts in data/examples.json) is read here to score results, never passed
to the pipeline. The pipeline sees only the stored claim row.

Appeal letters are generated as in production (probable_payer_error), so
the latency and token figures are for the whole analysis. The API key is
never printed; at the end the script checks the log does not contain it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from app.analysis.pipeline import analyze
from app.api.main import load_services
from app.core.config import get_settings
from app.db import queries
from app.db.extract import orm_to_row
from app.db.session import make_engine, make_session_factory
from scripts.inspect_retrieval import example_row

SAMPLE_SIZE = 40
SAMPLE_SEED = 2026
RULE = "=" * 110


def pct(values: List[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]


async def run(args, emit) -> None:
    t = time.time()
    services = load_services()
    s = get_settings()
    emit(f"Stage 5 evaluation: full pipeline with the real models; LLM {s.llm_model} (key from .env, not shown)")
    emit(f"Models loaded in {time.time() - t:.1f} s")

    records = json.loads(Path(args.data).read_text(encoding="utf-8"))
    denied = [r for r in records if not r["was_paid"]]
    sample = random.Random(SAMPLE_SEED).sample(denied, SAMPLE_SIZE)
    examples = json.loads(Path(args.examples).read_text(encoding="utf-8"))

    engine = make_engine()
    results: Dict[str, List[dict]] = {"examples": [], "sample": []}
    try:
        async with make_session_factory(engine)() as session:
            emit(f"\n{RULE}\nA. EXAMPLE CASES ({len(examples)})\n{RULE}")
            for ex in examples:
                row = await example_row(session, ex)
                a = await analyze(session, row, services)
                results["examples"].append(record(emit, ex["id"], ex["carc"], a, ex.get("expected_verdict"),
                                                  category=a.verdict.category.value))

            if args.examples_only:
                sample = []
            else:
                emit(f"\n{RULE}\nB. RANDOM SAMPLE: {SAMPLE_SIZE} of {len(denied)} generated denials "
                     f"(seed {SAMPLE_SEED})\n{RULE}")
            for rec in sample:
                gt = rec["ground_truth"]
                claim = await queries.get_claim(session, rec["edi_835"]["claim"]["pc_ClaimID"])
                a = await analyze(session, orm_to_row(claim), services)
                results["sample"].append(record(emit, claim.claim_id, claim.carc, a, gt["expected_verdict"],
                                                category=gt["denial_category"], scenario=gt["scenario"]))
    finally:
        await engine.dispose()

    for part, rows in results.items():
        if rows:
            summary(emit, part, rows)


def record(emit, name, carc, a, expected, *, category, scenario=None) -> dict:
    u = a.usage()
    tokens = u["prompt_tokens"] + u["completion_tokens"]
    ok = a.verdict.verdict.value == expected
    emit(f"{'OK  ' if ok else 'DIFF'} {name:28} CARC {carc or '-':4} {category:20} "
         f"got {a.verdict.verdict.value:21} expected {expected:21} "
         f"{a.total_seconds:5.1f}s {u['llm_calls']} calls {tokens:6} tok | stage1 {a.extraction.status}; "
         f"stage2 {a.explanation.status}; letter {'yes' if a.letter else '-'}")
    if not ok:
        emit(f"      reason (code): {a.verdict.line}")
        if scenario:
            emit(f"      ground-truth scenario: {scenario}")
        for line in a.extraction.describe().splitlines():
            emit(f"      stage 1: {line}")
    if u["failed_calls"]:
        emit(f"      failed LLM calls: {u['failed_calls']}")
    return {"name": name, "category": category, "expected": expected, "got": a.verdict.verdict.value,
            "seconds": a.total_seconds, "steps": u["seconds_by_step"], "calls": u["llm_calls"],
            "prompt": u["prompt_tokens"], "completion": u["completion_tokens"], "failed": u["failed_calls"],
            "stage2": a.explanation.status, "letter": a.letter is not None}


def summary(emit, part, rows) -> None:
    emit(f"\n{RULE}\nSUMMARY {part.upper()} ({len(rows)} claims)\n{RULE}")
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    emit(f"{'category':22} {'n':>3} {'agree':>6}   confusion (expected -> got: count)")
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        agree = sum(r["expected"] == r["got"] for r in rs)
        conf = Counter((r["expected"], r["got"]) for r in rs if r["expected"] != r["got"])
        emit(f"{cat:22} {len(rs):>3} {agree:>3}/{len(rs):<3}  "
             + ("; ".join(f"{e} -> {g}: {n}" for (e, g), n in conf.items()) or "-"))
    agree = sum(r["expected"] == r["got"] for r in rows)
    emit(f"{'TOTAL':22} {len(rows):>3} {agree:>3}/{len(rows):<3}  ({100 * agree / len(rows):.0f}%)")

    secs = [r["seconds"] for r in rows]
    emit(f"\nlatency per claim (s): mean {statistics.mean(secs):.1f}, median {statistics.median(secs):.1f}, "
         f"p90 {pct(secs, 0.9):.1f}, max {max(secs):.1f}")
    steps = defaultdict(list)
    for r in rows:
        for k, v in r["steps"].items():
            if k != "total":
                steps[k].append(v)
    emit("mean seconds by step (claims where the step ran): "
         + ", ".join(f"{k} {statistics.mean(v):.1f} (n={len(v)})" for k, v in steps.items()))
    prompt, completion = sum(r["prompt"] for r in rows), sum(r["completion"] for r in rows)
    emit(f"tokens: {prompt + completion} total (prompt {prompt}, completion {completion}); "
         f"mean {(prompt + completion) / len(rows):.0f} per claim; LLM calls {sum(r['calls'] for r in rows)}; "
         f"failed calls {sum(r['failed'] for r in rows)}; explanation fallbacks "
         f"{sum(r['stage2'] != 'ok' for r in rows)}; letters {sum(r['letter'] for r in rows)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/stage-5-eval.txt")
    parser.add_argument("--data", default="data/synthetic_claims.json")
    parser.add_argument("--examples", default="data/examples.json")
    parser.add_argument("--examples-only", action="store_true", help="skip the random sample (part B)")
    args = parser.parse_args()
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        def emit(text: str = "") -> None:
            fh.write(text + "\n")
            fh.flush()
            print(text, flush=True)

        asyncio.run(run(args, emit))
    key = get_settings().llm_api_key
    leaked = bool(key) and key in out.read_text(encoding="utf-8")
    with out.open("a", encoding="utf-8") as fh:
        fh.write(f"\nAPI key check: the key is {'PRESENT - DO NOT COMMIT' if leaked else 'not present'} in this log.\n")
    print(f"wrote {out}; API key in log: {leaked}")
    sys.exit(1 if leaked else 0)


if __name__ == "__main__":
    main()
