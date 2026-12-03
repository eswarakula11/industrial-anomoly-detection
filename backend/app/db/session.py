"""Database engine and session management.

Auto-detects SQLite vs PostgreSQL and configures the engine accordingly.
SQLite is the default for local development — no setup required.
"""

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from app.core.config import settings
from app.core.logging import logger
from app.db.base import Base

_is_sqlite = settings.DATABASE_URL.startswith("sqlite")

if _is_sqlite:
    # SQLite: no pool_size / max_overflow; enable WAL for better concurrency
    engine = create_engine(
        settings.DATABASE_URL,
        connect_args={"check_same_thread": False},
        echo=False,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

else:
    # PostgreSQL (or other)
    engine = create_engine(
        settings.DATABASE_URL,
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        echo=False,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """FastAPI dependency: yield a database session.

    Uses the module-level SessionLocal so test overrides in conftest work.
    """
    import app.db.session as _self
    db = _self.SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables automatically from SQLAlchemy models.

    Called at application startup. Safe to call multiple times — only creates
    tables that don't already exist.
    """
    import app.db.session as _self  # late import to pick up patched engine
    # Import all models so they are registered with Base before create_all
    from app.db.models import all_models  # noqa: F401

    logger.info(f"Initialising database ({settings.DATABASE_URL.split('://')[0]})...")
    # Use _self.engine so conftest engine-replacement is respected
    Base.metadata.create_all(bind=_self.engine)
    logger.info("Database tables ready.")
