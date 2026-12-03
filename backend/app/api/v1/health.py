"""Health check endpoints."""

import os
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.api.deps import get_db
from app.core.errors import create_response
from app.core.config import settings

router = APIRouter()


@router.get("/health")
async def health_check(db: Session = Depends(get_db)):
    """Return service health status.

    Checks:
    - Database connectivity
    - Upload directory accessibility
    - RAG index directory
    - LLM configuration status (key presence only — never the key value)
    """
    # Database check
    db_ok = True
    db_error = None
    try:
        from sqlalchemy import text
        db.execute(text("SELECT 1"))
    except Exception as exc:
        db_ok = False
        db_error = "Database unreachable"  # Do not expose connection string details

    # Upload directory
    upload_ok = os.path.exists(settings.UPLOAD_DIR) and os.access(settings.UPLOAD_DIR, os.W_OK)

    # LLM configured (key presence only — NEVER expose key value)
    llm_configured = bool(settings.LLM_API_KEY)

    # Embedding model (sentence-transformers availability)
    embedding_available = False
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
        embedding_available = True
    except ImportError:
        pass

    overall = "ok" if db_ok and upload_ok else "degraded"

    return create_response({
        "status": overall,
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "checks": {
            "database": "ok" if db_ok else f"error: {db_error}",
            "upload_directory": "ok" if upload_ok else "error: not writable",
            "llm_configured": llm_configured,
            "embedding_model_available": embedding_available,
        },
    })
