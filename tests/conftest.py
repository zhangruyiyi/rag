"""Shared test fixtures."""
import pytest
import os
import shutil
import tempfile


@pytest.fixture
def temp_dir():
    """Create a temporary directory, cleaned up after test."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_config():
    """Return a sample config dict for testing."""
    return {
        "embedder": {
            "model": "bge-m3",
            "base_url": "http://localhost:11434",
            "batch_size": 8,
        },
        "generator": {
            "model": "qwen3",
            "base_url": "http://localhost:11434",
            "temperature": 0.1,
            "context_window": 4096,
        },
        "vector_store": {
            "persist_dir": "/tmp/test_chroma",
            "default_top_k": 3,
        },
        "loader": {
            "chunk_size": 512,
            "overlap": 128,
        },
        "server": {
            "host": "127.0.0.1",
            "port": 8000,
        },
    }
