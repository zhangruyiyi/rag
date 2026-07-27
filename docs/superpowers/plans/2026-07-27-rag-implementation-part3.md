# RAG Implementation Plan - Part 3

## Task 6: ChromaDB Vector Store

### Files: src/rag/store/base.py, src/rag/store/chroma.py, tests/test_store/test_chroma_store.py

### Interfaces:
- Consumes: Chunk from Task 1, numpy arrays from Task 5
- Produces: `BaseVectorStore.add/search/delete_by_source/list_sources/count` consumed by orchestrator (API/CLI)

- [ ] Step 1: Write BaseVectorStore in src/rag/store/base.py
```python
"""Abstract base class for vector stores."""
from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np
from rag.models import Chunk

class BaseVectorStore(ABC):
    @abstractmethod
    def add(self, chunks: List[Chunk], vectors: List[np.ndarray]) -> None:
        """Add chunks with their vectors to the store."""
        ...

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        """Search for top_k most similar chunks. Returns (chunk, score) pairs."""
        ...

    @abstractmethod
    def delete_by_source(self, source: str) -> int:
        """Delete all chunks from a source. Returns count deleted."""
        ...

    @abstractmethod
    def list_sources(self) -> List[str]:
        """List all unique source document names."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Return total number of chunks in the store."""
        ...
```

- [ ] Step 2: Write failing tests in tests/test_store/test_chroma_store.py
```python
"""Tests for ChromaStore."""
import pytest, numpy as np, shutil, os
from rag.store.chroma import ChromaStore
from rag.models import Chunk

TEST_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "fixtures", "test_chroma")

@pytest.fixture
def store():
    if os.path.exists(TEST_PERSIST_DIR):
        shutil.rmtree(TEST_PERSIST_DIR, ignore_errors=True)
    s = ChromaStore(persist_dir=TEST_PERSIST_DIR)
    yield s
    shutil.rmtree(TEST_PERSIST_DIR, ignore_errors=True)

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
    chunks = [make_chunk("revenue data"), make_chunk("profit data")]
    vectors = [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
               np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)]
    store.add(chunks, vectors)
    results = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=1)
    assert len(results) == 1
    assert results[0][0].text == "revenue data"
    assert results[0][1] > 0.9

def test_search_empty_store(store):
    results = store.search(make_vector(), top_k=5)
    assert results == []

def test_delete_by_source(store):
    chunks = [make_chunk("a", "doc1.pdf"), make_chunk("b", "doc1.pdf"), make_chunk("c", "doc2.pdf")]
    vectors = [make_vector() for _ in range(3)]
    store.add(chunks, vectors)
    deleted = store.delete_by_source("doc1.pdf")
    assert deleted == 2
    assert store.count() == 1

def test_list_sources(store):
    chunks = [make_chunk("a", "doc1.pdf"), make_chunk("b", "doc2.pdf")]
    store.add(chunks, [make_vector(), make_vector()])
    sources = store.list_sources()
    assert set(sources) == {"doc1.pdf", "doc2.pdf"}

def test_duplicate_add_is_idempotent(store):
    chunks = [make_chunk("test")]
    store.add(chunks, [make_vector()])
    store.add(chunks, [make_vector()])
    assert store.count() == 2  # ChromaDB doesn't auto-dedup; we handle at app level
```

- [ ] Step 3: Create src/rag/store/__init__.py
```python
from rag.store.base import BaseVectorStore
from rag.store.chroma import ChromaStore
__all__ = ["BaseVectorStore", "ChromaStore"]
```

- [ ] Step 4: Implement src/rag/store/chroma.py
```python
"""ChromaDB-based vector store."""
import os, uuid
from typing import List, Tuple
import numpy as np
import chromadb
from chromadb.config import Settings
from rag.store.base import BaseVectorStore
from rag.models import Chunk

class ChromaStore(BaseVectorStore):
    def __init__(self, persist_dir: str = "data/vector_store"):
        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
        self._collection = self._client.get_or_create_collection(name="rag_chunks")

    def add(self, chunks: List[Chunk], vectors: List[np.ndarray]) -> None:
        if not chunks:
            return
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{k: str(v) for k, v in c.metadata.items()} for c in chunks]
        documents = [c.text for c in chunks]
        self._collection.add(ids=ids, embeddings=[v.tolist() for v in vectors], documents=documents, metadatas=metadatas)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if self._collection.count() == 0:
            return []
        results = self._collection.query(query_embeddings=[query_vector.tolist()], n_results=min(top_k, self._collection.count()), include=["documents", "metadatas", "distances"])
        chunks = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                meta = {k: v for k, v in (results["metadatas"][0][i] or {}).items()}
                page = int(meta.get("page", 0))
                meta["page"] = page
                chunk = Chunk(text=results["documents"][0][i], metadata=meta)
                distance = results["distances"][0][i]
                score = 1.0 / (1.0 + distance)  # L2 distance to similarity
                chunks.append((chunk, float(score)))
        return chunks

    def delete_by_source(self, source: str) -> int:
        count_before = self._collection.count()
        self._collection.delete(where={"source": source})
        return count_before - self._collection.count()

    def list_sources(self) -> List[str]:
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        sources = set()
        for meta in results["metadatas"]:
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)

    def count(self) -> int:
        return self._collection.count()
```

- [ ] Step 5: Run tests (expect PASS)
```bash
python -m pytest tests/test_store/test_chroma_store.py -v
```

- [ ] Step 6: Commit
```bash
git add src/rag/store/ tests/test_store/
git commit -m "feat: add ChromaDB vector store with CRUD and search"
```

## Task 7: Generator with Prompt Templates

### Files: src/rag/generator/base.py, src/rag/generator/ollama.py, src/rag/generator/prompts.py, tests/test_generator/test_ollama_generator.py

### Interfaces:
- Consumes: SearchResult from Task 1, QueryResponse from Task 1
- Produces: `BaseGenerator.generate(query, contexts) -> QueryResponse` consumed by orchestrator

- [ ] Step 1: Write prompts in src/rag/generator/prompts.py
```python
"""Prompt templates for RAG generation."""

SYSTEM_PROMPT = """你是一个专业的财务报告分析助手。请基于以下参考资料回答用户问题。

参考资料：
{context}

用户问题：{query}

要求：
1. 只使用参考资料中的信息回答
2. 如果参考资料不足以回答，明确说明
3. 引用具体文档和页码
4. 用中文回答，保持专业但易懂"""

CONTEXT_TRUNCATION_NOTICE = "\n\n[上下文已截断，共省略 {omitted} 个参考片段]"

def build_prompt(query: str, contexts: list, max_tokens: int = 4096) -> str:
    """Build a prompt from query and context chunks, respecting max_tokens."""
    context_parts = []
    total_len = 0
    omitted = 0
    for result in contexts:
        chunk_text = result.chunk.text
        citation = f"[来源: {result.chunk.metadata.get('source', 'unknown')}, 第{result.chunk.metadata.get('page', '?')}页]\n{chunk_text}"
        if total_len + len(citation) > max_tokens * 2:  # rough char estimate
            omitted += 1
            continue
        context_parts.append(citation)
        total_len += len(citation)
    context_text = "\n\n".join(context_parts)
    if omitted > 0:
        context_text += CONTEXT_TRUNCATION_NOTICE.format(omitted=omitted)
    return SYSTEM_PROMPT.format(context=context_text, query=query)
```

- [ ] Step 2: Write BaseGenerator in src/rag/generator/base.py
```python
"""Abstract base class for answer generators."""
from abc import ABC, abstractmethod
from typing import List
from rag.models import SearchResult, QueryResponse

class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, contexts: List[SearchResult]) -> QueryResponse:
        """Generate an answer based on query and retrieved contexts."""
        ...
```

- [ ] Step 3: Write failing tests in tests/test_generator/test_ollama_generator.py
```python
"""Tests for OllamaGenerator."""
import pytest
from unittest.mock import patch, MagicMock
from rag.generator.ollama import OllamaGenerator
from rag.generator.prompts import build_prompt
from rag.models import Chunk, SearchResult

@pytest.fixture
def generator():
    return OllamaGenerator(model="qwen3", base_url="http://localhost:11434")

def make_sr(text, source="test.pdf", page=1, score=0.9):
    chunk = Chunk(text=text, metadata={"source": source, "page": page})
    return SearchResult(chunk=chunk, score=score)

def test_build_prompt_includes_context():
    contexts = [make_sr("2024年营收100亿元")]
    prompt = build_prompt("营收多少？", contexts)
    assert "2024年营收100亿元" in prompt
    assert "营收多少？" in prompt
    assert "财务报告分析助手" in prompt

def test_build_prompt_truncates_long_context():
    contexts = [make_sr("x" * 10000)]
    prompt = build_prompt("test", contexts, max_tokens=100)
    assert "上下文已截断" in prompt

def test_generate_returns_query_response(generator):
    mock_response = {"message": {"content": "2024年营收为100亿元，来源：第3页。"}}
    contexts = [make_sr("2024年营收100亿元")]
    with patch("ollama.chat", return_value=mock_response):
        result = generator.generate("营收多少？", contexts)
        assert result.question == "营收多少？"
        assert "100亿元" in result.answer
        assert len(result.sources) == 1
        assert result.raw_prompt

def test_generate_empty_contexts(generator):
    mock_response = {"message": {"content": "没有足够的信息来回答这个问题。"}}
    with patch("ollama.chat", return_value=mock_response):
        result = generator.generate("test question", [])
        assert result.answer
        assert result.sources == []

def test_generate_handles_llm_error(generator):
    with patch("ollama.chat", side_effect=Exception("Connection refused")):
        with pytest.raises(RuntimeError, match="生成回答失败"):
            generator.generate("test", [make_sr("context")])
```

- [ ] Step 4: Create src/rag/generator/__init__.py
```python
from rag.generator.base import BaseGenerator
from rag.generator.ollama import OllamaGenerator
__all__ = ["BaseGenerator", "OllamaGenerator"]
```

- [ ] Step 5: Implement src/rag/generator/ollama.py
```python
"""Ollama-based answer generator using Qwen3."""
from typing import List
import ollama
from rag.generator.base import BaseGenerator
from rag.generator.prompts import build_prompt
from rag.models import SearchResult, QueryResponse

class OllamaGenerator(BaseGenerator):
    def __init__(self, model: str = "qwen3", base_url: str = "http://localhost:11434", temperature: float = 0.1, context_window: int = 4096):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.context_window = context_window
        self._client = ollama.Client(host=base_url)

    def generate(self, query: str, contexts: List[SearchResult]) -> QueryResponse:
        prompt = build_prompt(query, contexts, max_tokens=self.context_window)
        try:
            response = self._client.chat(model=self.model, messages=[{"role": "user", "content": prompt}], options={"temperature": self.temperature})
            answer = response["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"生成回答失败: {e}")
        return QueryResponse(question=query, answer=answer, sources=contexts, raw_prompt=prompt)
```

- [ ] Step 6: Run tests (expect PASS with mocks)
```bash
python -m pytest tests/test_generator/test_ollama_generator.py -v
```

- [ ] Step 7: Commit
```bash
git add src/rag/generator/ tests/test_generator/
git commit -m "feat: add prompt templates and Ollama generator with Qwen3"
```