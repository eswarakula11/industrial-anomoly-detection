"""Verify Firebase ID tokens on protected API and uploaded-file requests."""

import logging
from collections.abc import Awaitable, Callable

import cachecontrol
import requests
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from google.auth.exceptions import GoogleAuthError, TransportError
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import id_token

from app.core.config import settings

logger = logging.getLogger("industrial_ai.firebase_auth")
_google_session = cachecontrol.CacheControl(requests.Session())
_google_request = GoogleAuthRequest(session=_google_session)


class FirebaseAuthConfigurationError(Exception):
    """Raised when Firebase token verification is not configured correctly."""


def verify_firebase_id_token(token: str) -> dict:
    if not settings.FIREBASE_PROJECT_ID:
        raise FirebaseAuthConfigurationError("FIREBASE_PROJECT_ID is not configured.")
    return id_token.verify_firebase_token(
        token,
        _google_request,
        audience=settings.FIREBASE_PROJECT_ID,
    )


async def authenticate_request(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    if not settings.FIREBASE_AUTH_ENABLED:
        return await call_next(request)
    if request.method == "OPTIONS" or _is_public_path(request.url.path):
        return await call_next(request)
    if not _requires_authentication(request.url.path):
        return await call_next(request)

    authorization = request.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return _auth_error(
            401,
            "AUTHENTICATION_REQUIRED",
            "A valid Firebase bearer token is required.",
        )

    try:
        request.state.firebase_user = verify_firebase_id_token(token.strip())
    except TransportError:
        logger.exception("Firebase token verification service is unavailable.")
        return _auth_error(
            503,
            "AUTHENTICATION_UNAVAILABLE",
            "Firebase token verification is temporarily unavailable.",
        )
    except FirebaseAuthConfigurationError:
        logger.exception("Firebase authentication is not configured.")
        return _auth_error(
            503,
            "AUTHENTICATION_UNAVAILABLE",
            "Firebase authentication is not configured on the backend.",
        )
    except (ValueError, GoogleAuthError):
        return _auth_error(
            401,
            "INVALID_AUTHENTICATION_TOKEN",
            "The Firebase bearer token is invalid or expired.",
        )

    return await call_next(request)


def _is_public_path(path: str) -> bool:
    return path.rstrip("/") == "/api/health"


def _requires_authentication(path: str) -> bool:
    return path == "/api" or path.startswith("/api/") or path.startswith("/uploads/")


def _auth_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "data": None,
            "error": {"code": code, "message": message, "details": []},
        },
        headers={"WWW-Authenticate": "Bearer"},
    )
