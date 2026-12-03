"""Custom exceptions and error handlers."""

from fastapi import Request
from fastapi.responses import JSONResponse
from typing import Any, Optional


class AppError(Exception):
    """Base application error."""

    def __init__(self, code: str, message: str, status_code: int = 400, details: Optional[list] = None):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or []
        super().__init__(message)


class ValidationError(AppError):
    def __init__(self, message: str, details: Optional[list] = None):
        super().__init__("VALIDATION_ERROR", message, 422, details)


class NotFoundError(AppError):
    def __init__(self, message: str):
        super().__init__("NOT_FOUND", message, 404)


class FileUploadError(AppError):
    def __init__(self, message: str):
        super().__init__("FILE_UPLOAD_ERROR", message, 400)


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Handle AppError exceptions with consistent envelope."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "data": None,
            "error": {"code": exc.code, "message": exc.message, "details": exc.details},
        },
    )


async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle unexpected exceptions."""
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "data": None,
            "error": {"code": "INTERNAL_ERROR", "message": "An unexpected error occurred", "details": []},
        },
    )


def create_response(data: Any) -> dict:
    """Create a success response envelope."""
    return {"status": "ok", "data": data, "error": None}
