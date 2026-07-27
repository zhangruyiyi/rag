"""Tests for OllamaEmbedder."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, PropertyMock
from rag.embedder.ollama import OllamaEmbedder


@pytest.fixture
def embedder():
    with patch("rag.embedder.ollama.ollama.Client"):
        return OllamaEmbedder(model="bge-m3", base_url="http://localhost:11434")


def test_embed_returns_correct_shape(embedder):
    mock_response = {"embeddings": [[0.1] * 1024, [0.2] * 1024]}
    embedder._client.embed = MagicMock(return_value=mock_response)
    results = embedder.embed(["text1", "text2"])
    assert len(results) == 2
    assert results[0].shape == (1024,)
    assert results[1].shape == (1024,)


def test_embed_empty_list(embedder):
    embedder._client.embed = MagicMock()
    results = embedder.embed([])
    assert results == []
    embedder._client.embed.assert_not_called()


def test_embed_query(embedder):
    mock_response = {"embeddings": [[0.1] * 1024]}
    embedder._client.embed = MagicMock(return_value=mock_response)
    result = embedder.embed_query("test query")
    assert result.shape == (1024,)


def test_embed_single_text(embedder):
    mock_response = {"embeddings": [[0.1] * 1024]}
    embedder._client.embed = MagicMock(return_value=mock_response)
    results = embedder.embed(["single text"])
    assert len(results) == 1


def test_batch_processing(embedder):
    texts = [f"text {i}" for i in range(100)]
    mock_embed = MagicMock()
    mock_embed.side_effect = [
        {"embeddings": [[0.1] * 1024] * len(b)}
        for b in [texts[:32], texts[32:64], texts[64:96], texts[96:]]
    ]
    embedder._client.embed = mock_embed
    results = embedder.embed(texts)
    assert len(results) == 100
    assert mock_embed.call_count == 4
