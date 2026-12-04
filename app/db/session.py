"""
Async engine and session factory.

Async because the API (FastAPI) is async; SQLite is reached through
aiosqlite. One engine per database URL.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.db.models import Base


def make_engine(url: Optional[str] = None) -> AsyncEngine:
    return create_async_engine(url or get_settings().database_url)


def make_session_factory(engine: AsyncEngine) -> async_sessionmaker:
    # expire_on_commit=False: objects stay readable after commit, which is
    # what a read-mostly API wants.
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_tables(engine: AsyncEngine, drop_first: bool = False) -> None:
    async with engine.begin() as conn:
        if drop_first:
            await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
