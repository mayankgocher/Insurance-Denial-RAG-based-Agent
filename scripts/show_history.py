"""
Print one patient's claims and the conservative-care history behind a procedure.

    python -m scripts.show_history                  # first knee/hip/MRI procedure in the database
    python -m scripts.show_history --claim SYN-26-000123

Reads only the database (no ground truth), so it shows exactly what the
medical-necessity check will see.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Optional

from sqlalchemy import select

from app.core.procedures import FORMAL_PT_CPTS, PROCEDURES, family_for_cpt, procedure_text
from app.db import queries
from app.db.models import Claim
from app.db.session import make_engine, make_session_factory


async def main(claim_id: Optional[str]) -> None:
    engine = make_engine()
    try:
        async with make_session_factory(engine)() as session:
            if claim_id:
                proc = await queries.get_claim(session, claim_id)
            else:
                family_cpts = sorted(c for c, p in PROCEDURES.items() if p.family)
                proc = (await session.scalars(select(Claim).where(Claim.cpt.in_(family_cpts))
                                              .order_by(Claim.claim_id).limit(1))).one()
            family = family_for_cpt(proc.cpt)
            print(f"Procedure claim {proc.claim_id}: {proc.payer} · CPT {proc.cpt} ({procedure_text(proc.cpt)}) "
                  f"· family {family.value if family else None} · service {proc.service_from} "
                  f"· dx {proc.principal_diagnosis} · paid={proc.was_paid} carc={proc.carc}")
            print(f"Patient {proc.subscriber_id}\n")

            all_claims = await queries.get_patient_claims(session, proc.subscriber_id)
            print(f"All claims for this patient ({len(all_claims)}):")
            for c in all_claims:
                print(f"  {c.claim_id}  {c.service_from}  cpt={c.cpt:<6} dx={c.principal_diagnosis or '-':<7} "
                      f"paid={str(c.was_paid):<5} carc={c.carc}")

            if family is None:
                print("\nNot a procedure with a family: no history query.")
                return
            visits = await queries.get_conservative_history(session, proc.subscriber_id, family, proc.service_from)
            print(f"\nConservative-care history for {family.value} before {proc.service_from} ({len(visits)} visits):")
            for v in visits:
                pt = " formal PT" if v.cpt in FORMAL_PT_CPTS else ""
                print(f"  {v.claim_id}  {v.service_from}  cpt={v.cpt} ({procedure_text(v.cpt)}){pt}")
            if visits:
                first = min(v.service_from for v in visits)
                pt_weeks = len({v.service_from.isocalendar()[:2] for v in visits if v.cpt in FORMAL_PT_CPTS})
                print(f"\nEarliest related visit: {first}; "
                      f"{(proc.service_from - first).days // 7} whole weeks before the procedure; "
                      f"formal PT in {pt_weeks} distinct ISO weeks.")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--claim", default=None, help="procedure claim id")
    asyncio.run(main(ap.parse_args().claim))
