"""
Pick the curated example cases (CLAUDE.md §12, "Example cases") and save
them to data/examples.json.

    python -m scripts.pick_examples

Each example is either an existing denied claim id, or a build spec for
/analysis/build (patient, payer, CPT, CARC). Candidates are found with
`ground_truth` (scenario) and, for the gap cases, with the patient history
computed from the database; the first candidate by claim id is taken, so
the choice is deterministic.

`expected_verdict` is stored for evaluation and display only. The analysis
pipeline never reads this file's expected fields, and ground truth itself
is not copied into the database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import select

from app.checks import medical_necessity
from app.core.enums import ProcedureFamily
from app.core.procedures import family_for_cpt, procedure_text
from app.db.extract import orm_to_row
from app.db.models import Claim
from app.db.session import make_engine, make_session_factory

KNEE_HIP = {ProcedureFamily.KNEE_REPLACEMENT, ProcedureFamily.HIP_REPLACEMENT}
GAP_MIN_WEEKS, GAP_MAX_PT = 13, 6        # >= 13 weeks of care, < 6 weeks formal PT (§12)


def _first(rows: List[dict]) -> Optional[dict]:
    return min(rows, key=lambda r: r["claim_id"]) if rows else None


async def main(data_path: Path, out_path: Path) -> None:
    truth = {r["edi_835"]["claim"]["pc_ClaimID"]: r["ground_truth"]
             for r in json.loads(data_path.read_text(encoding="utf-8"))}
    engine = make_engine()
    examples: List[Dict[str, Any]] = []
    try:
        async with make_session_factory(engine)() as session:
            rows = [orm_to_row(c) for c in (await session.execute(select(Claim))).scalars()]
            denied = [r for r in rows if not r["was_paid"]]

            async def gap(r: dict) -> Optional[tuple]:
                f = await medical_necessity.gather(session, r)
                ok = f.conservative_weeks >= GAP_MIN_WEEKS and f.formal_pt_weeks < GAP_MAX_PT
                return (f.conservative_weeks, f.formal_pt_weeks) if ok else None

            def claim_case(key: str, title: str, why: str, pick: Callable[[dict], bool]) -> None:
                cands = [r for r in denied if pick(r)]
                r = _first(cands)
                if r is None:
                    print(f"!! no candidate for {key}")
                    return
                examples.append({"id": key, "title": title, "why": why, "kind": "claim", "claim_id": r["claim_id"],
                                 "payer": r["payer"], "cpt": r["cpt"], "carc": r["carc"],
                                 "expected_verdict": truth[r["claim_id"]]["expected_verdict"],
                                 "candidates": len(cands), "candidate_ids": sorted(c["claim_id"] for c in cands)[:5]})

            # 1. Aetna gap patient, existing CARC 50 denial on a knee/hip procedure.
            aetna = []
            for r in denied:
                if r["payer"] == "AETNA" and r["carc"] == "50" and family_for_cpt(r["cpt"] or "") in KNEE_HIP:
                    g = await gap(r)
                    if g:
                        aetna.append((r, g))
            r, (weeks, pt) = min(aetna, key=lambda x: x[0]["claim_id"])
            examples.append({
                "id": "aetna_gap_necessity", "title": "Aetna knee/hip: long conservative care, little formal PT",
                "why": f"{weeks} weeks of conservative care but {pt} weeks of formal PT; Aetna requires half "
                       f"of >=12 weeks as formal PT. Same history pattern as the Cigna case.",
                "kind": "claim", "claim_id": r["claim_id"], "payer": r["payer"], "cpt": r["cpt"], "carc": r["carc"],
                "expected_verdict": truth[r["claim_id"]]["expected_verdict"],
                "candidates": len(aetna), "candidate_ids": sorted(x[0]["claim_id"] for x in aetna)[:5]})

            # 2. Cigna gap patient: in the data Cigna PAID these surgeries (consistent with its rule),
            #    so this case is a build spec: the patient's own surgery CPT + CARC 50.
            cigna = []
            for r in rows:
                if (r["was_paid"] and r["payer"] == "CIGNA" and family_for_cpt(r["cpt"] or "") in KNEE_HIP):
                    g = await gap(r)
                    if g:
                        cigna.append((r, g))
            r, (weeks, pt) = min(cigna, key=lambda x: (x[0]["subscriber_id"], x[0]["claim_id"]))
            examples.append({
                "id": "cigna_gap_necessity", "title": "Cigna knee/hip: same history pattern, denied as not necessary",
                "why": f"{weeks} weeks of provider-directed care, {pt} weeks formal PT; Cigna asks for >=3 months "
                       f"of care with no separate PT minimum, so the denial looks wrong.",
                "kind": "build",
                "build": {"patient_id": r["subscriber_id"], "payer": "CIGNA", "cpt": r["cpt"], "carc": "50"},
                "payer": "CIGNA", "cpt": r["cpt"], "carc": "50",
                "expected_verdict": "probable_payer_error",
                "based_on_paid_claim": r["claim_id"],
                "candidates": len(cigna), "candidate_ids": sorted(x[0]["subscriber_id"] for x in cigna)[:5]})

            gt = lambda r: truth[r["claim_id"]]
            claim_case("auth_on_claim_denied", "Prior auth on the claim, denied anyway",
                       "CARC 197 although the claim carries an authorization number.",
                       lambda r: gt(r)["scenario"] == "auth_on_claim_denied_anyway")
            claim_case("uhc_necessity", "UHC medical-necessity denial (criteria not public)",
                       "UHC's knee/hip policies defer to InterQual, which is not in the corpus: abstain.",
                       lambda r: r["payer"] == "UHC" and gt(r)["denial_category"] == "medical_necessity"
                       and family_for_cpt(r["cpt"] or "") in KNEE_HIP)
            claim_case("medicare_late_filing", "Medicare claim filed after 12 months",
                       "CARC 29 on a Medicare claim filed late with no delay reason.",
                       lambda r: r["payer"] == "MEDICARE" and gt(r)["scenario"] == "late_no_delay_reason")
            claim_case("cigna_on_time_late_filing", "Cigna on-time claim denied for late filing",
                       "Filed within Cigna's 90-day limit, denied with CARC 29 anyway.",
                       lambda r: r["payer"] == "CIGNA" and gt(r)["scenario"] == "on_time_denied_anyway")
            claim_case("exact_duplicate", "Exact duplicate", "An identical earlier claim exists: valid denial.",
                       lambda r: gt(r)["scenario"] == "exact_duplicate")
            claim_case("duplicate_no_prior", "Flagged duplicate, no earlier claim",
                       "CARC 18 but no matching earlier claim exists.",
                       lambda r: gt(r)["scenario"] == "no_prior_claim_flagged_duplicate")
            claim_case("missing_field", "Missing information (field really empty)",
                       "CARC 16 with a RARC pointing at a field that is empty on the claim.",
                       lambda r: gt(r)["scenario"] == "missing_field")
            claim_case("plan_exclusion", "Plan exclusion",
                       "Benefit-plan exclusion: plan documents are not public, so human review.",
                       lambda r: gt(r)["scenario"] == "plan_exclusion")
    finally:
        await engine.dispose()

    out_path.write_text(json.dumps(examples, indent=2), encoding="utf-8")
    print(f"Wrote {len(examples)} examples to {out_path}\n")
    for e in examples:
        ref = e.get("claim_id") or f"build {e['build']}"
        print(f"{e['id']:28} {e['payer']:9} CPT {e['cpt']} ({procedure_text(e['cpt'] or '')}) CARC {e['carc']:4} "
              f"expected {e['expected_verdict']:21} candidates {e['candidates']:3}  {ref}")
        print(f"{'':28} {e['why']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synthetic_claims.json", type=Path)
    ap.add_argument("--out", default="data/examples.json", type=Path)
    a = ap.parse_args()
    asyncio.run(main(a.data, a.out))
