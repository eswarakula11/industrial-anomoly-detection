"""Pytest configuration — ensures test database uses fresh schema from current models.

This overrides the database engine to use a temporary in-memory SQLite database
that is created from the current SQLAlchemy models, guaranteeing the latest schema
(including new columns added in later phases).
"""

import pytest
import tempfile
import os
import shutil


@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Create a fresh database from current models before running any test.

    Uses a temporary file-based SQLite database to ensure all model columns
    (including those added in later phases) are present.
    """
    # Create a temp directory for the test database
    test_db_dir = tempfile.mkdtemp(prefix="test_db_")
    test_db_path = os.path.join(test_db_dir, "test_industrial_ai.db")

    # Override the settings to use the test database
    from app.core.config import settings
    original_db_url = settings.DATABASE_URL
    original_firebase_auth_enabled = settings.FIREBASE_AUTH_ENABLED
    settings.DATABASE_URL = f"sqlite:///{test_db_path}"
    settings.FIREBASE_AUTH_ENABLED = False

    # Recreate the engine with the test database
    from app.db import session as db_session
    original_engine = db_session.engine
    original_session_local = db_session.SessionLocal

    # Create new engine for the test database
    from sqlalchemy import create_engine, event
    new_engine = create_engine(
        settings.DATABASE_URL,
        connect_args={"check_same_thread": False},
        echo=False,
    )

    @event.listens_for(new_engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    from sqlalchemy.orm import sessionmaker
    new_session_local = sessionmaker(autocommit=False, autoflush=False, bind=new_engine)

    # Replace the engine and session
    db_session.engine = new_engine
    db_session.SessionLocal = new_session_local

    # Create all tables from current models
    from app.db.base import Base
    from app.db.models import all_models  # noqa: F401 — ensure all models are loaded
    Base.metadata.create_all(bind=new_engine)

    yield

    # Cleanup
    db_session.engine = original_engine
    db_session.SessionLocal = original_session_local
    settings.DATABASE_URL = original_db_url
    settings.FIREBASE_AUTH_ENABLED = original_firebase_auth_enabled
    shutil.rmtree(test_db_dir, ignore_errors=True)
