"""
Stage 6 live run: batch triage of a sample of stored denials, with the real
LLM writing the manager summary (one call per batch).

    python -m scripts.triage_batch --sample 100 --out logs/stage-6-triage.txt

Logs the elbow curve and the chosen k, each cluster (label, purity, count,
dollars, expected recovery, the claims' recovery estimates), the summary
with its number check, and timing and tokens. The API key is never printed;
at the end the script checks the log does not contain it.

No ground truth is read: triage does not produce verdicts.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections import Counter
from pathlib import Path

from app.analysis.pipeline import UnavailableClient
from app.batch.service import DEFAULT_SAMPLE_SEED, run_batch, sample_ids
from app.batch.summary import dollars, pct
from app.batch.triage import FEATURE_WEIGHTS
from app.core.config import get_settings
from app.db.session import make_engine, make_session_factory
from app.llm.client import LLMError, OpenAICompatibleClient

RULE = "=" * 100


async def run(args, emit) -> None:
    s = get_settings()
    try:
        client = OpenAICompatibleClient(s)
        emit(f"Stage 6 batch triage; LLM {s.llm_model} for the summary (key from .env, not shown)")
    except LLMError as exc:
        client = UnavailableClient(str(exc))
        emit(f"Stage 6 batch triage; LLM unavailable ({exc}); the summary will be the code fallback")
    emit(f"Sample: {args.sample} stored denials, seed {args.seed}. Feature weights: {FEATURE_WEIGHTS}")

    engine = make_engine()
    try:
        async with make_session_factory(engine)() as session:
            ids = await sample_ids(session, args.sample, args.seed)
            t = time.perf_counter()
            outcome = await run_batch(session, ids, client)
            seconds = time.perf_counter() - t
    finally:
        await engine.dispose()

    r, summary = outcome.result, outcome.summary
    emit(f"\n{RULE}\nELBOW (KMeans inertia for each k; k chosen at the largest gap below the first-last line)\n{RULE}")
    top = max(i for _, i in r.inertia)
    for k, inertia in r.inertia:
        emit(f"k={k:<3} inertia {inertia:9.1f}  {'#' * int(50 * inertia / top)}{'   <- chosen' if k == r.k else ''}")

    emit(f"\n{RULE}\nCLUSTERS ranked by expected recovery (k={r.k})\n{RULE}")
    emit(f"Batch: {len(r.claims)} claims, {dollars(r.total_amount)} billed, expected recovery "
         f"{dollars(r.expected_recovery)}; claims without an estimate: {r.no_estimate}")
    for c in r.clusters:
        emit(f"\n#{c.rank} {c.label}")
        emit(f"   {len(c.claims)} claims, {dollars(c.total_amount)} billed, expected recovery "
             f"{dollars(c.expected_recovery)}, without estimate {c.no_estimate}")
        emit(f"   purity: payer {pct(c.purity['payer'])}, CARC {pct(c.purity['carc'])}, CPT {pct(c.purity['cpt'])}, "
             f"all three {pct(c.purity['all'])}")
        for name, attr in (("payers", "payer"), ("CARCs", "carc"), ("CPTs", "cpt")):
            counts = Counter(getattr(b, attr) for b in c.claims).most_common()
            emit(f"   {name:7} " + ", ".join(f"{v} x{n}" for v, n in counts))
        for b in sorted(c.claims, key=lambda b: -b.expected_recovery)[:3]:
            emit(f"   top claim {b.claim_id}: {dollars(b.amount)} x {b.estimate.label} -> "
                 f"{dollars(b.expected_recovery)}")

    emit(f"\n{RULE}\nMANAGER SUMMARY (status {summary.status})\n{RULE}")
    emit(summary.text)
    emit(f"\nnumbers not found in the input: {summary.unsupported_numbers or 'none'}")
    if summary.errors:
        emit(f"errors: {summary.errors}")
    recs = outcome.llm.records
    emit(f"\nTime for the whole batch (statistics, clustering, summary): {seconds:.1f} s; LLM calls {len(recs)}; "
         f"tokens prompt {sum(x.prompt_tokens for x in recs)}, completion {sum(x.completion_tokens for x in recs)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument("--out", default="logs/stage-6-triage.txt")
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
