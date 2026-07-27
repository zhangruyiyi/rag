"""Tests for FastAPI routes."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from rag.api.server import create_app
from rag.models import Chunk, SearchResult, QueryResponse


@pytest.fixture
def mock_loader():
    loader = MagicMock()
    loader.load.return_value = [
        Chunk(
            text="test chunk",
            metadata={"source": "t.pdf", "page": 1},
        )
    ]
    return loader


@pytest.fixture
def mock_embedder():
    emb = MagicMock()
    emb.embed.return_value = [
        np.array([0.1] * 4, dtype=np.float32)
    ]
    emb.embed_query.return_value = np.array(
        [0.1] * 4, dtype=np.float32
    )
    return emb


@pytest.fixture
def mock_store():
    store = MagicMock()
    store.count.return_value = 1
    store.list_sources.return_value = ["t.pdf"]
    store.search.return_value = [
        (
            Chunk(
                text="ctx",
                metadata={"source": "t.pdf"},
            ),
            0.95,
        )
    ]
    return store


@pytest.fixture
def mock_generator():
    gen = MagicMock()
    gen.generate.return_value = QueryResponse(
        question="q?",
        answer="ans",
        sources=[],
        raw_prompt="prompt",
    )
    return gen


@pytest.fixture
def client(mock_loader, mock_embedder, mock_store, mock_generator):
    app = create_app(
        loader=mock_loader,
        embedder=mock_embedder,
        store=mock_store,
        generator=mock_generator,
    )
    return TestClient(app)


def test_health(client):
    with patch(
        "ollama.list",
        return_value={"models": [{"name": "qwen3"}, {"name": "bge-m3"}]},
    ):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ollama"] is True
        assert data["store"] is True


def test_index_success(client):
    response = client.post(
        "/index", json={"file_path": "test.pdf"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"


def test_index_file_not_found(client, mock_loader):
    mock_loader.load.side_effect = FileNotFoundError("not found")
    response = client.post(
        "/index", json={"file_path": "missing.pdf"}
    )
    assert response.status_code == 404


def test_query_success(client):
    response = client.post(
        "/query", json={"question": "test?", "top_k": 3}
    )
    assert response.status_code == 200
    assert "answer" in response.json()


def test_query_empty_index(client, mock_store):
    mock_store.count.return_value = 0
    response = client.post(
        "/query", json={"question": "test?"}
    )
    assert response.status_code == 400


def test_query_empty_question(client):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_index_status(client):
    response = client.get("/index/status")
    assert response.status_code == 200
    assert "t.pdf" in response.json()["sources"]


def test_delete_index(client, mock_store):
    mock_store.delete_by_source.return_value = 1
    response = client.delete("/index/t.pdf")
    assert response.status_code == 200
    assert response.json()["deleted"] == 1
