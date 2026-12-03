"""FastAPI dependency injection helpers."""

from sqlalchemy.orm import Session


def get_db():
    """Yield a database session.

    Uses dynamic import of SessionLocal so test conftest engine-replacement
    is respected — avoids capturing the original engine at import time.
    """
    import app.db.session as db_session
    db = db_session.SessionLocal()
    try:
        yield db
    finally:
        db.close()
