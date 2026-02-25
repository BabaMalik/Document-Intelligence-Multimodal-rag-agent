import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from httpx import AsyncClient, ASGITransport

from app.main import app


@pytest.fixture
async def client():
    """Async test client with mocked dependencies."""
    # Mock the lifespan resources
    with patch("app.core.dependencies.init_resources", new_callable=AsyncMock), \
         patch("app.core.dependencies.shutdown_resources", new_callable=AsyncMock), \
         patch("app.core.dependencies._chroma_client") as mock_chroma:

        mock_chroma.list_collections.return_value = []

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


@pytest.mark.asyncio
async def test_health_endpoint(client):
    """Health endpoint should return 200 with status ok."""
    with patch("app.api.routes.health.get_chroma_client") as mock_get:
        mock_client = MagicMock()
        mock_client.list_collections.return_value = []
        mock_get.return_value = mock_client

        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "chromadb" in data


@pytest.mark.asyncio
async def test_ingest_rejects_non_pdf(client):
    """Ingest endpoint should reject non-PDF files."""
    response = await client.post(
        "/api/v1/ingest",
        files={"file": ("test.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


@pytest.mark.asyncio
async def test_query_validation(client):
    """Query endpoint should validate request body."""
    response = await client.post(
        "/api/v1/query",
        json={"question": ""},  # Empty question
    )
    assert response.status_code == 422  # Pydantic validation error


@pytest.mark.asyncio
async def test_evaluation_not_found(client):
    """Evaluation endpoint should return 404 for missing query_id."""
    with patch("app.api.routes.evaluate._get_eval_store") as mock_store:
        mock_store.return_value.get_by_query_id.return_value = None

        response = await client.get("/api/v1/evaluations/nonexistent-id")

    assert response.status_code == 404
