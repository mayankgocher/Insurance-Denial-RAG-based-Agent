"""
Load generated claim records into the database.

Kept separate from `scripts/seed_db.py` so tests can seed a temporary
database with exactly the same code the script uses.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import AsyncEngine

from app.db.extract import row_from_record
from app.db.models import Claim
from app.db.session import create_tables

BATCH_SIZE = 500


async def seed_records(engine: AsyncEngine, records: Iterable[Dict[str, Any]], *, reset: bool = True) -> int:
    """
    Insert records and return the row count in the table afterwards.

    reset=True drops and recreates the table first, so re-running the seed
    gives the same database instead of failing on duplicate claim ids.
    """
    await create_tables(engine, drop_first=reset)
    rows = [row_from_record(r) for r in records]
    async with engine.begin() as conn:
        for i in range(0, len(rows), BATCH_SIZE):
            await conn.execute(insert(Claim), rows[i:i + BATCH_SIZE])
    async with engine.connect() as conn:
        return (await conn.execute(select(func.count()).select_from(Claim))).scalar_one()
