"""Tests for ChromaStore."""
import pytest
import numpy as np
import shutil
import os
from rag.store.chroma import ChromaStore
from rag.models import Chunk


@pytest.fixture
def store(tmp_path):
    """Create a store with a unique temp dir per test."""
    persist_dir = str(tmp_path / "chroma_test")
    s = ChromaStore(persist_dir=persist_dir)
    yield s
    # Clean up client resources
    del s


def make_chunk(text, source="test.pdf", page=1):
    return Chunk(text=text, metadata={"source": source, "page": page})


def make_vector(dim=4):
    return np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)


def test_add_and_count(store):
    chunks = [make_chunk("hello"), make_chunk("world")]
    vectors = [make_vector(), make_vector()]
    store.add(chunks, vectors)
    assert store.count() == 2


def test_search_returns_results(store):
    chunks = [
        make_chunk("revenue data"),
        make_chunk("profit data"),
    ]
    vectors = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    ]
    store.add(chunks, vectors)
    results = store.search(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=1
    )
    assert len(results) == 1
    assert results[0][0].text == "revenue data"
    assert results[0][1] > 0.9


def test_search_empty_store(store):
    results = store.search(make_vector(), top_k=5)
    assert results == []


def test_delete_by_source(store):
    chunks = [
        make_chunk("a", "doc1.pdf"),
        make_chunk("b", "doc1.pdf"),
        make_chunk("c", "doc2.pdf"),
    ]
    vectors = [make_vector() for _ in range(3)]
    store.add(chunks, vectors)
    deleted = store.delete_by_source("doc1.pdf")
    assert deleted == 2
    assert store.count() == 1


def test_list_sources(store):
    chunks = [
        make_chunk("a", "doc1.pdf"),
        make_chunk("b", "doc2.pdf"),
    ]
    store.add(chunks, [make_vector(), make_vector()])
    sources = store.list_sources()
    assert set(sources) == {"doc1.pdf", "doc2.pdf"}
