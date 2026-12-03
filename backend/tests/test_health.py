"""Basic health check test for the FastAPI backend."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create a test client without database dependency."""
    from app.main import app
    return TestClient(app)


def test_health_endpoint(client):
    """Test that the health endpoint returns 200 and correct envelope."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    # Phase 13: health response uses "ok" or "degraded" (not "healthy")
    assert data["data"]["status"] in ("ok", "degraded", "healthy")


def test_root_endpoint(client):
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "version" in data


def test_error_envelope(client):
    """Test that errors use the standard envelope."""
    response = client.get("/api/datasets/nonexistent-uuid")
    assert response.status_code == 404
    data = response.json()
    assert data["status"] == "error"
    assert data["error"]["code"] == "NOT_FOUND"
