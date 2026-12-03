"""FastAPI application entry point."""

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from app.core.config import settings
from app.core.logging import setup_logging, logger
from app.core.errors import AppError, app_error_handler, generic_error_handler
from app.api.v1 import api_router
from app.middleware.firebase_auth import authenticate_request

# ---------------------------------------------------------------------------
# File upload security: allowed extensions and MIME types
# ---------------------------------------------------------------------------

ALLOWED_UPLOAD_EXTENSIONS = {
    # Images
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp",
    # Tabular / sensor
    ".csv", ".xlsx", ".xls",
    # Documents
    ".pdf", ".docx", ".txt", ".json",
    # Archives
    ".zip",
}

MAX_UPLOAD_BYTES = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    setup_logging()
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # Ensure required directories exist
    for d in [settings.UPLOAD_DIR, settings.RAG_INDEX_PATH,
              os.path.join(settings.UPLOAD_DIR, "documents"),
              os.path.join(settings.UPLOAD_DIR, "reports"),
              os.path.join(settings.UPLOAD_DIR, "gradcam"),
              os.path.join(settings.UPLOAD_DIR, "anomaly_maps")]:
        os.makedirs(d, exist_ok=True)
    logger.info("Upload directories ready.")

    # Auto-create all database tables
    from app.db.session import init_db
    init_db()
    logger.info("Database tables ready.")

    yield
    logger.info("Shutting down application.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Multimodal Industrial Anomaly Detection & Root-Cause Analysis API. "
        "Phases 1–13 complete."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# CORS — explicit origins only, no wildcard in production
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)

# ---------------------------------------------------------------------------
# Request size enforcement middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def require_firebase_auth(request: Request, call_next):
    """Protect API and uploaded-file endpoints with Firebase ID tokens."""
    return await authenticate_request(request, call_next)


@app.middleware("http")
async def enforce_max_upload_size(request: Request, call_next):
    """Reject requests larger than MAX_UPLOAD_SIZE_MB before reading the body."""
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content={
                "status": "error",
                "data": None,
                "error": {
                    "code": "FILE_TOO_LARGE",
                    "message": f"Request body exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                    "details": [],
                },
            },
        )
    return await call_next(request)

# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
app.add_exception_handler(AppError, app_error_handler)
app.add_exception_handler(Exception, generic_error_handler)

# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
app.include_router(api_router)

# ---------------------------------------------------------------------------
# Serve uploaded files (for images, heatmaps, reports)
# ---------------------------------------------------------------------------
if os.path.exists(settings.UPLOAD_DIR):
    app.mount("/uploads", StaticFiles(directory=settings.UPLOAD_DIR), name="uploads")


# ---------------------------------------------------------------------------
# Root + readiness
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    """Root endpoint — basic service info."""
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/ready")
async def readiness():
    """Kubernetes-style readiness probe — verifies DB is accessible."""
    try:
        from app.db.session import SessionLocal
        db = SessionLocal()
        db.execute(__import__("sqlalchemy").text("SELECT 1"))
        db.close()
        return {"status": "ready", "database": "ok"}
    except Exception as exc:
        logging.getLogger("industrial_ai").error(f"Readiness check failed: {exc}")
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "database": str(exc)},
        )
