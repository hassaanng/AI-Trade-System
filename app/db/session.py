"""
Database session management. Async engine for the app, sync engine for
scripts/notebooks/migrations that don't want to deal with asyncio.

Design note: engines are created LAZILY (on first use), not at module import
time. Building the engine eagerly at import means simply `import`-ing this
module — which happens transitively any time the dashboard API, or any
module that uses it, gets imported for testing — tries to load the Postgres
driver and construct a connection pool immediately. That breaks unit testing
(can't import the API module without a real Postgres driver installed and
reachable) and is also bad production practice: a misconfigured DB URL
should surface when the app actually tries to use the DB, with a clear
error, not crash bafflingly during import before logging is even set up.
"""
from contextlib import asynccontextmanager
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import sessionmaker, Session

from app.core.config import get_settings
from app.db.models import Base

_async_engine: Optional[AsyncEngine] = None
_async_session_factory = None
_sync_engine: Optional[Engine] = None
_sync_session_factory = None


def get_async_engine() -> AsyncEngine:
    global _async_engine
    if _async_engine is None:
        settings = get_settings()
        _async_engine = create_async_engine(
            settings.database_url, pool_size=10, max_overflow=20, echo=False
        )
    return _async_engine


def _get_async_session_factory():
    global _async_session_factory
    if _async_session_factory is None:
        _async_session_factory = async_sessionmaker(
            get_async_engine(), expire_on_commit=False, class_=AsyncSession
        )
    return _async_session_factory


class _AsyncSessionLocalProxy:
    """
    Callable proxy so existing code can keep writing `AsyncSessionLocal()`
    exactly as if it were the sessionmaker directly, while the real
    sessionmaker (and the engine underneath it) is only constructed on
    first actual call — not at import time.
    """
    def __call__(self, *args, **kwargs):
        return _get_async_session_factory()(*args, **kwargs)


AsyncSessionLocal = _AsyncSessionLocalProxy()


@asynccontextmanager
async def get_async_session():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_sync_engine() -> Engine:
    global _sync_engine
    if _sync_engine is None:
        settings = get_settings()
        _sync_engine = create_engine(settings.sync_database_url, pool_size=5, echo=False)
    return _sync_engine


def get_sync_session() -> Session:
    global _sync_session_factory
    if _sync_session_factory is None:
        _sync_session_factory = sessionmaker(bind=get_sync_engine())
    return _sync_session_factory()


def init_db_sync():
    """Create all tables. Idempotent. For first-time setup / dev only —
    use Alembic migrations for anything beyond local dev."""
    Base.metadata.create_all(bind=get_sync_engine())


async def init_db_async():
    async with get_async_engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
