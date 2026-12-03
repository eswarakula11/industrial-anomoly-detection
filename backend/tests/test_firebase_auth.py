"""Tests for Firebase token enforcement on backend routes."""

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.middleware import firebase_auth


def test_health_endpoint_remains_public(monkeypatch):
    monkeypatch.setattr(settings, "FIREBASE_AUTH_ENABLED", True)

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200


def test_protected_api_requires_bearer_token(monkeypatch):
    monkeypatch.setattr(settings, "FIREBASE_AUTH_ENABLED", True)

    with TestClient(app) as client:
        response = client.get("/api/datasets")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "AUTHENTICATION_REQUIRED"


def test_uploaded_files_require_bearer_token(monkeypatch):
    monkeypatch.setattr(settings, "FIREBASE_AUTH_ENABLED", True)

    with TestClient(app) as client:
        response = client.get("/uploads/private-image.png")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "AUTHENTICATION_REQUIRED"


def test_valid_firebase_token_allows_api_request(monkeypatch):
    monkeypatch.setattr(settings, "FIREBASE_AUTH_ENABLED", True)
    monkeypatch.setattr(
        firebase_auth,
        "verify_firebase_id_token",
        lambda token: {"uid": "test-user"},
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/datasets",
            headers={"Authorization": "Bearer test-token"},
        )

    assert response.status_code == 200


def test_invalid_firebase_token_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "FIREBASE_AUTH_ENABLED", True)

    def reject_token(token):
        raise ValueError("invalid test token")

    monkeypatch.setattr(firebase_auth, "verify_firebase_id_token", reject_token)
    with TestClient(app) as client:
        response = client.get(
            "/api/datasets",
            headers={"Authorization": "Bearer bad-token"},
        )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "INVALID_AUTHENTICATION_TOKEN"
