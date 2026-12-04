"""
Shared fixtures.

The dataset is generated in-process (seed 42, 400 patients, the same call
the CLI makes), so tests do not depend on data/synthetic_claims.json
existing. The seeded database is a temporary SQLite file, never denials.db.

`ground_truth` is read here only to check results; it never enters the
database (see test_db.py).
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from app.data.synthetic_generator import generate_dataset
from app.db.seed import seed_records
from app.db.session import make_engine


@pytest.fixture(scope="session")
def dataset() -> List[Dict[str, Any]]:
    return generate_dataset(n_patients=400, seed=42)


@pytest.fixture(scope="session")
def seeded_db_url(dataset, tmp_path_factory) -> str:
    """Seed once per test session; each test opens its own engine on this file."""
    url = f"sqlite+aiosqlite:///{(tmp_path_factory.mktemp('db') / 'test.db').as_posix()}"

    async def _seed() -> int:
        engine = make_engine(url)
        try:
            return await seed_records(engine, dataset)
        finally:
            await engine.dispose()

    n = asyncio.run(_seed())
    assert n == len(dataset)
    return url
