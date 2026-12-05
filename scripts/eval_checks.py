"""
Stage-2 evaluation report: check verdicts vs ground truth, and how recovery
estimates spread over the fallback levels.

    python -m scripts.eval_checks

Reads the seeded database (DATABASE_URL) for the analysis and
data/synthetic_claims.json for ground truth. Ground truth is used here only
to score results. Timely filing and medical necessity use the hand-supplied
thresholds in app/eval/checks_eval.py (what CLAUDE.md §5 says the corpus states).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from app.core.payers import payer_key
from app.db.session import make_engine, make_session_factory
from app.eval.checks_eval import confusion, evaluate_denials
from app.stats.recovery import SMALL_SAMPLE, StatsLevel, recovery_estimate

VERDICTS = ["valid_denial", "probable_payer_error", "needs_human_review"]
NO_LLM = {"prior_auth", "duplicate", "missing_information"}


def print_matrix(category: str, counts: Counter) -> None:
    total = sum(counts.values())
    agree = sum(n for (e, p), n in counts.items() if e == p)
    tag = "no LLM needed" if category in NO_LLM else (
        "hand-supplied thresholds" if category in {"timely_filing", "medical_necessity"} else "no check -> review")
    print(f"\n{category}  ({tag}): {agree}/{total} agree ({100 * agree / total:.1f}%)")
    print(f"  {'expected \\ predicted':<24}" + "".join(f"{v:>22}" for v in VERDICTS))
    for e in VERDICTS:
        print(f"  {e:<24}" + "".join(f"{counts.get((e, p), 0):>22}" for p in VERDICTS))


async def main(data_path: Path) -> None:
    records = json.loads(data_path.read_text(encoding="utf-8"))
    engine = make_engine()
    try:
        async with make_session_factory(engine)() as session:
            rows = await evaluate_denials(session, records)
            print(f"Denied claims evaluated: {len(rows)}")
            table = confusion(rows)
            for category in sorted(table, key=lambda c: (c not in NO_LLM, c)):
                print_matrix(category, table[category])
            wrong = [r for r in rows if r.expected != r.predicted]
            print(f"\nDisagreements: {len(wrong)}")
            for r in wrong:
                print(f"  {r.claim_id} {r.category}/{r.scenario}: expected {r.expected}, got {r.line}")

            print("\nExample reason lines (first of each category/scenario):")
            seen = set()
            for r in rows:
                if (r.category, r.scenario) not in seen:
                    seen.add((r.category, r.scenario))
                    print(f"  [{r.category}/{r.scenario}] {r.reason}")

            # Recovery estimates for every denial, leaving the claim out of its own cohort.
            levels, small = Counter(), 0
            examples = {}
            for rec in records:
                if rec["was_paid"]:
                    continue
                c = rec["edi_835"]["claim"]
                est = await recovery_estimate(
                    session, payer=payer_key(rec["edi_835"]["payment"]["cp_PayerName"]).value,
                    carc=rec["edi_835"]["adjustments"][0]["pcla_AdjustmentReason"],
                    cpt=rec["edi_837"]["service_lines"][0]["cd_ProcedureCode"], exclude_claim_id=c["pc_ClaimID"])
                levels[est.level] += 1
                small += est.small_sample
                examples.setdefault(est.level, (c["pc_ClaimID"], est.label))
            n = sum(levels.values())
            print(f"\nRecovery estimates for {n} denials (claim excluded from its own cohort):")
            for level in StatsLevel:
                print(f"  {level.value:<16} {levels[level]:>4}  ({100 * levels[level] / n:.1f}%)")
            print(f"  small sample (n < {SMALL_SAMPLE}): {small} ({100 * small / n:.1f}%)")
            print("Example labels:")
            for level, (cid, label) in examples.items():
                print(f"  {level.value:<16} {cid}: {label}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synthetic_claims.json", type=Path)
    asyncio.run(main(ap.parse_args().data))
