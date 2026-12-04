"""
Load the generated claims file into the SQLite database.

    python -m scripts.seed_db                     # data/synthetic_claims.json -> DATABASE_URL
    python -m scripts.seed_db --data other.json

Drops and recreates the `claims` table, inserts every record, then prints
counts and checks that the table holds exactly as many rows as the file.
Ground truth in the file is never stored (see app/db/models.py).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from sqlalchemy import func, select

from app.core.config import get_settings
from app.db.models import Claim
from app.db.seed import seed_records
from app.db.session import make_engine


async def main(data_path: Path, db_url: str) -> int:
    records = json.loads(data_path.read_text(encoding="utf-8"))
    print(f"Read {len(records)} records from {data_path}")
    print(f"Database: {db_url}")

    engine = make_engine(db_url)
    try:
        n_rows = await seed_records(engine, records)
        async with engine.connect() as conn:
            async def scalar(stmt):
                return (await conn.execute(stmt)).scalar_one()

            patients = await scalar(select(func.count(func.distinct(Claim.subscriber_id))))
            denied = await scalar(select(func.count()).select_from(Claim).where(Claim.was_paid.is_(False)))
            by_payer = (await conn.execute(
                select(Claim.payer, func.count()).group_by(Claim.payer).order_by(Claim.payer))).all()
            by_outcome = (await conn.execute(
                select(Claim.outcome, func.count()).group_by(Claim.outcome).order_by(Claim.outcome))).all()
            cols = [c.name for c in Claim.__table__.columns]
    finally:
        await engine.dispose()

    print(f"Rows in claims table: {n_rows}")
    print(f"Distinct patients:    {patients}")
    print(f"Denied claims:        {denied}")
    print("By payer:   " + ", ".join(f"{p}={n}" for p, n in by_payer))
    print("By outcome: " + ", ".join(f"{o}={n}" for o, n in by_outcome))
    print(f"ground_truth column present: {'ground_truth' in cols}")

    if n_rows != len(records):
        print(f"ERROR: file has {len(records)} records but table has {n_rows} rows")
        return 1
    print("OK: every generated claim was loaded.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synthetic_claims.json", type=Path)
    ap.add_argument("--db", default=None, help="database URL (default: DATABASE_URL from .env)")
    args = ap.parse_args()
    sys.exit(asyncio.run(main(args.data, args.db or get_settings().database_url)))
