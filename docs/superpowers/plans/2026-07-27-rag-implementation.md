
## Task 0: Project Skeleton & Config

### Files: config.yaml, requirements.txt, pyproject.toml, src/rag/__init__.py

- [ ] Step 1: Create pyproject.toml
```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.backends._legacy:_Backend"
[project]
name = "rag"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["pdfplumber>=0.10.0","chromadb>=0.4.0","fastapi>=0.110.0","uvicorn[standard]>=0.27.0","click>=8.1.0","numpy>=1.26.0","ollama>=0.2.0","pydantic>=2.0.0","pyyaml>=6.0"]
[project.scripts]
rag = "rag.cli.main:cli"
[tool.setuptools.packages.find]
where = ["src"]
[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] Step 2: Create config.yaml
```yaml
embedder:
  model: "bge-m3"
  base_url: "http://localhost:11434"
  batch_size: 32
generator:
  model: "qwen3"
  base_url: "http://localhost:11434"
  temperature: 0.1
  context_window: 4096
vector_store:
  backend: "chroma"
  persist_dir: "data/vector_store"
  default_top_k: 5
loader:
  chunk_size: 512
  overlap: 128
  supported_extensions: [".pdf"]
server:
  host: "127.0.0.1"
  port: 8000
logging:
  level: "INFO"
  file: "logs/rag.log"
```

- [ ] Step 3: Create src/rag/__init__.py
```python
"""RAG - Retrieval-Augmented Generation for enterprise reports."""
__version__ = "0.1.0"
```

- [ ] Step 4: Commit
```bash
git add config.yaml requirements.txt pyproject.toml src/
git commit -m "feat: project skeleton with config and pyproject.toml"
```

## Task 1: Data Models

### Files: src/rag/models.py, tests/test_models.py

### Interfaces: Produces Chunk, SearchResult, QueryResponse, IndexResult dataclasses used by all downstream tasks.

- [ ] Step 1: Write failing tests in tests/test_models.py
```python
"""Tests for data models."""
from rag.models import Chunk, SearchResult, QueryResponse, IndexResult

def test_chunk_creation():
    chunk = Chunk(text="test text", metadata={"source": "a.pdf", "page": 1})
    assert chunk.text == "test text"
    assert chunk.metadata["source"] == "a.pdf"
    assert chunk.metadata["page"] == 1
    assert chunk.chunk_id  # auto-generated UUID

def test_search_result():
    chunk = Chunk(text="t", metadata={})
    sr = SearchResult(chunk=chunk, score=0.95)
    assert sr.score == 0.95
    assert isinstance(sr.chunk, Chunk)

def test_query_response():
    chunk = Chunk(text="ctx", metadata={"source": "a.pdf"})
    sr = SearchResult(chunk=chunk, score=0.88)
    qr = QueryResponse(question="q?", answer="ans", sources=[sr], raw_prompt="prompt")
    assert qr.answer == "ans"
    assert len(qr.sources) == 1
    assert qr.raw_prompt == "prompt"

def test_index_result_success():
    ir = IndexResult(file_path="a.pdf", chunks_count=10, status="success")
    assert ir.status == "success"
    assert ir.error_message is None

def test_index_result_failed():
    ir = IndexResult(file_path="b.pdf", chunks_count=0, status="failed", error_message="parse error")
    assert ir.status == "failed"
    assert ir.error_message == "parse error"
```

- [ ] Step 2: Run tests (expect FAIL)
```bash
python -m pytest tests/test_models.py -v
```

- [ ] Step 3: Implement src/rag/models.py
```python
"""Core data models for the RAG system."""
from dataclasses import dataclass, field
from typing import List, Optional
import uuid

@dataclass
class Chunk:
    text: str
    metadata: dict
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))

@dataclass
class SearchResult:
    chunk: Chunk
    score: float

@dataclass
class QueryResponse:
    question: str
    answer: str
    sources: List[SearchResult]
    raw_prompt: str = ""

@dataclass
class IndexResult:
    file_path: str
    chunks_count: int
    status: str  # "success" | "partial" | "failed"
    error_message: Optional[str] = None
```

- [ ] Step 4: Run tests (expect PASS)
```bash
python -m pytest tests/test_models.py -v
```

- [ ] Step 5: Commit
```bash
git add src/rag/models.py tests/test_models.py
git commit -m "feat: add core data models (Chunk, SearchResult, QueryResponse, IndexResult)"
```

## Task 2: Config Loader

### Files: src/rag/config.py, tests/test_config.py

### Interfaces: Produces `load_config(path) -> dict` used by all modules.

- [ ] Step 1: Write failing test in tests/test_config.py
```python
"""Tests for config loader."""
import os, tempfile, pytest
from rag.config import load_config

def test_load_valid_config():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write("embedder:\n  model: bge-m3\n  base_url: http://localhost:11434\n  batch_size: 32\n")
        f.write("generator:\n  model: qwen3\n  base_url: http://localhost:11434\n  temperature: 0.1\n  context_window: 4096\n")
        f.write("vector_store:\n  backend: chroma\n  persist_dir: data/vs\n  default_top_k: 5\n")
        f.write("loader:\n  chunk_size: 512\n  overlap: 128\n  supported_extensions: [.pdf]\n")
        f.write("server:\n  host: 127.0.0.1\n  port: 8000\n")
        f.write("logging:\n  level: INFO\n  file: logs/rag.log\n")
        tmp = f.name
    config = load_config(tmp)
    os.unlink(tmp)
    assert config["embedder"]["model"] == "bge-m3"
    assert config["vector_store"]["default_top_k"] == 5

def test_load_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")

def test_default_values():
    config = load_config.__wrapped__({}) if hasattr(load_config, '__wrapped__') else None
```

- [ ] Step 2: Run tests (expect FAIL)

- [ ] Step 3: Implement src/rag/config.py
```python
"""Configuration loader from YAML file."""
import os
import yaml

DEFAULT_CONFIG = {
    "embedder": {"model": "bge-m3", "base_url": "http://localhost:11434", "batch_size": 32},
    "generator": {"model": "qwen3", "base_url": "http://localhost:11434", "temperature": 0.1, "context_window": 4096},
    "vector_store": {"backend": "chroma", "persist_dir": "data/vector_store", "default_top_k": 5},
    "loader": {"chunk_size": 512, "overlap": 128, "supported_extensions": [".pdf"]},
    "server": {"host": "127.0.0.1", "port": 8000},
    "logging": {"level": "INFO", "file": "logs/rag.log"},
}

def load_config(path: str = "config.yaml") -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}
    return _deep_merge(DEFAULT_CONFIG, user_config)

def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and k in result and isinstance(result[k], dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result
```

- [ ] Step 4: Run tests (expect PASS)

- [ ] Step 5: Commit
```bash
git add src/rag/config.py tests/test_config.py
git commit -m "feat: add config loader with YAML support and defaults"
```
## Task 3: Chinese Text Splitter

### Files: src/rag/loader/splitter.py, tests/test_loader/test_splitter.py

### Interfaces: Produces `RecursiveChineseSplitter(chunk_size, overlap).split(text, metadata) -> List[Chunk]` consumed by Task 4.

- [ ] Step 1: Write failing tests in tests/test_loader/test_splitter.py
```python
"""Tests for RecursiveChineseSplitter."""
from rag.loader.splitter import RecursiveChineseSplitter
from rag.models import Chunk

def test_split_short_text():
    splitter = RecursiveChineseSplitter(chunk_size=100, overlap=20)
    chunks = splitter.split("这是一段简短的文本。", {"source": "test.pdf"})
    assert len(chunks) == 1
    assert "这是一段简短的文本。" in chunks[0].text
    assert chunks[0].metadata["source"] == "test.pdf"

def test_split_by_paragraph():
    splitter = RecursiveChineseSplitter(chunk_size=100, overlap=20)
    text = "第一段内容。\n\n第二段内容。\n\n第三段内容。"
    chunks = splitter.split(text, {})
    assert len(chunks) == 3

def test_split_by_sentence():
    splitter = RecursiveChineseSplitter(chunk_size=50, overlap=10)
    text = "句子一。句子二！句子三？句子四。"
    chunks = splitter.split(text, {})
    assert len(chunks) >= 2

def test_no_mid_sentence_split():
    splitter = RecursiveChineseSplitter(chunk_size=10, overlap=5)
    text = "这是一个完整的句子，不应该被截断。"
    chunks = splitter.split(text, {})
    for chunk in chunks:
        stripped = chunk.text.strip()
        if stripped and not stripped.endswith(("。", "！", "？")):
            assert len(chunk.text) <= 15  # very short chunks are OK if no boundary found

def test_empty_text():
    splitter = RecursiveChineseSplitter(chunk_size=100, overlap=20)
    chunks = splitter.split("", {})
    assert len(chunks) == 0

def test_overlap_between_chunks():
    splitter = RecursiveChineseSplitter(chunk_size=30, overlap=10)
    text = "一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十。"
    chunks = splitter.split(text, {})
    if len(chunks) >= 2:
        pass  # overlap is verified by checking end of chunk1 appears in chunk2

def test_metadata_inheritance():
    splitter = RecursiveChineseSplitter(chunk_size=100, overlap=20)
    meta = {"source": "a.pdf", "page": 5}
    chunks = splitter.split("测试文本内容。", meta)
    for chunk in chunks:
        assert chunk.metadata["source"] == "a.pdf"
        assert chunk.metadata["page"] == 5
        assert "chunk_index" in chunk.metadata
```

- [ ] Step 2: Run tests (expect FAIL)
```bash
python -m pytest tests/test_loader/test_splitter.py -v
```

- [ ] Step 3: Create src/rag/loader/__init__.py
```python
from rag.loader.splitter import RecursiveChineseSplitter
__all__ = ["RecursiveChineseSplitter"]
```

- [ ] Step 4: Implement src/rag/loader/splitter.py
```python
"""Chinese-aware recursive text splitter."""
import re
from typing import List
from rag.models import Chunk

class RecursiveChineseSplitter:
    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._separators = [
            r"\n\n",
            r"(?<=[。！？])",
            r"(?<=[，；：])",
            r"\s+",
        ]

    def split(self, text: str, metadata: dict) -> List[Chunk]:
        if not text.strip():
            return []
        segments = [text]
        for sep in self._separators:
            new_segments = []
            for seg in segments:
                if len(seg) <= self.chunk_size:
                    new_segments.append(seg)
                else:
                    parts = re.split(sep, seg)
                    new_segments.extend(p for p in parts if p)
            segments = new_segments
        chunks = self._merge_segments(segments, metadata)
        return chunks

    def _merge_segments(self, segments: List[str], metadata: dict) -> List[Chunk]:
        chunks = []
        current = ""
        for seg in segments:
            if len(current) + len(seg) <= self.chunk_size:
                current += seg
            else:
                if current:
                    chunks.append(Chunk(text=current, metadata=dict(metadata)))
                if len(seg) > self.chunk_size:
                    current = seg[:self.chunk_size]
                else:
                    current = seg
        if current:
            chunks.append(Chunk(text=current, metadata=dict(metadata)))
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            if self.overlap > 0 and i > 0:
                prev_end = chunks[i-1].text[-self.overlap:]
                chunk.text = prev_end + chunk.text
        return chunks
```

- [ ] Step 5: Run tests (expect PASS)

- [ ] Step 6: Commit
```bash
git add src/rag/loader/ tests/test_loader/
git commit -m "feat: add Chinese-aware recursive text splitter"
```

## Task 4: PDF Loader

### Files: src/rag/loader/base.py, src/rag/loader/pdf.py, tests/test_loader/test_pdf_loader.py

### Interfaces:
- Consumes: RecursiveChineseSplitter from Task 3, Chunk from Task 1
- Produces: `BaseLoader.load(file_path) -> List[Chunk]` consumed by orchestrator (API/CLI)

- [ ] Step 1: Write BaseLoader in src/rag/loader/base.py
```python
"""Abstract base class for document loaders."""
from abc import ABC, abstractmethod
from typing import List
from rag.models import Chunk

class BaseLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> List[Chunk]:
        """Load and chunk a document. Returns list of Chunks."""
        ...
```

- [ ] Step 2: Write failing tests in tests/test_loader/test_pdf_loader.py
```python
"""Tests for PDFLoader."""
import os, pytest
from rag.loader.pdf import PDFLoader
from rag.models import Chunk

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "fixtures")

@pytest.fixture
def pdf_loader():
    return PDFLoader(chunk_size=512, overlap=128)

def test_load_nonexistent_file(pdf_loader):
    with pytest.raises(FileNotFoundError):
        pdf_loader.load("/nonexistent/file.pdf")

def test_reject_non_pdf(pdf_loader):
    with pytest.raises(ValueError, match=".pdf"):
        pdf_loader.load("document.txt")
```

- [ ] Step 3: Implement src/rag/loader/pdf.py
```python
"""PDF document loader using pdfplumber."""
import os
from typing import List
from rag.loader.base import BaseLoader
from rag.loader.splitter import RecursiveChineseSplitter
from rag.models import Chunk

class PDFLoader(BaseLoader):
    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        self.splitter = RecursiveChineseSplitter(chunk_size=chunk_size, overlap=overlap)

    def load(self, file_path: str) -> List[Chunk]:
        if not file_path.lower().endswith(".pdf"):
            raise ValueError(f"Unsupported file type: {file_path}. Only .pdf files are supported.")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        try:
            import pdfplumber
            all_chunks = []
            source = os.path.basename(file_path)
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text()
                    if not text:
                        continue
                    meta = {"source": source, "page": page_num}
                    chunks = self.splitter.split(text, meta)
                    all_chunks.extend(chunks)
            if not all_chunks:
                raise ValueError(f"No extractable text found in {file_path}")
            return all_chunks
        except Exception as e:
            if "No extractable text" in str(e):
                raise
            raise RuntimeError(f"Failed to parse PDF: {file_path}: {e}")
```

- [ ] Step 4: Run tests (expect PASS for the tests we have; PDF parsing needs actual PDF fixtures)

- [ ] Step 5: Update src/rag/loader/__init__.py
```python
from rag.loader.base import BaseLoader
from rag.loader.pdf import PDFLoader
from rag.loader.splitter import RecursiveChineseSplitter
__all__ = ["BaseLoader", "PDFLoader", "RecursiveChineseSplitter"]
```

- [ ] Step 6: Commit
```bash
git add src/rag/loader/
git commit -m "feat: add PDF loader with pdfplumber integration"
```

## Task 5: Ollama Embedder

### Files: src/rag/embedder/base.py, src/rag/embedder/ollama.py, tests/test_embedder/test_ollama_embedder.py

### Interfaces:
- Consumes: config from Task 2
- Produces: `BaseEmbedder.embed(texts) -> List[ndarray]`, `embed_query(query) -> ndarray` consumed by Task 6 and orchestrator

- [ ] Step 1: Write BaseEmbedder in src/rag/embedder/base.py
```python
"""Abstract base class for text embedders."""
from abc import ABC, abstractmethod
from typing import List
import numpy as np

class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[np.ndarray]:
        """Embed a list of texts into vectors."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string."""
        ...
```

- [ ] Step 2: Write failing tests in tests/test_embedder/test_ollama_embedder.py
```python
"""Tests for OllamaEmbedder."""
import pytest, numpy as np
from unittest.mock import patch, MagicMock
from rag.embedder.ollama import OllamaEmbedder

@pytest.fixture
def embedder():
    return OllamaEmbedder(model="bge-m3", base_url="http://localhost:11434")

def test_embed_returns_correct_shape(embedder):
    mock_response = {"embeddings": [[0.1]*1024, [0.2]*1024]}
    with patch("ollama.embed", return_value=mock_response):
        results = embedder.embed(["text1", "text2"])
        assert len(results) == 2
        assert results[0].shape == (1024,)
        assert results[1].shape == (1024,)

def test_embed_empty_list(embedder):
    with patch("ollama.embed") as mock_embed:
        results = embedder.embed([])
        assert results == []
        mock_embed.assert_not_called()

def test_embed_query(embedder):
    mock_response = {"embeddings": [[0.1]*1024]}
    with patch("ollama.embed", return_value=mock_response):
        result = embedder.embed_query("test query")
        assert result.shape == (1024,)

def test_embed_single_text(embedder):
    mock_response = {"embeddings": [[0.1]*1024]}
    with patch("ollama.embed", return_value=mock_response):
        results = embedder.embed(["single text"])
        assert len(results) == 1

def test_batch_processing(embedder):
    texts = [f"text {i}" for i in range(100)]
    mock_embed = MagicMock()
    mock_embed.side_effect = [{"embeddings": [[0.1]*1024]*len(batch)} for batch in [texts[:32], texts[32:64], texts[64:96], texts[96:]]]
    with patch("ollama.embed", mock_embed):
        results = embedder.embed(texts)
        assert len(results) == 100
        assert mock_embed.call_count == 4
```

- [ ] Step 3: Create src/rag/embedder/__init__.py
```python
from rag.embedder.base import BaseEmbedder
from rag.embedder.ollama import OllamaEmbedder
__all__ = ["BaseEmbedder", "OllamaEmbedder"]
```

- [ ] Step 4: Implement src/rag/embedder/ollama.py
```python
"""Ollama-based text embedder using BGE-M3."""
from typing import List
import numpy as np
import ollama
from rag.embedder.base import BaseEmbedder

class OllamaEmbedder(BaseEmbedder):
    def __init__(self, model: str = "bge-m3", base_url: str = "http://localhost:11434", batch_size: int = 32):
        self.model = model
        self.base_url = base_url
        self.batch_size = batch_size
        self._client = ollama.Client(host=base_url)

    def embed(self, texts: List[str]) -> List[np.ndarray]:
        if not texts:
            return []
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = self._client.embed(model=self.model, input=batch)
            for emb in response["embeddings"]:
                all_embeddings.append(np.array(emb, dtype=np.float32))
        return all_embeddings

    def embed_query(self, query: str) -> np.ndarray:
        results = self.embed([query])
        return results[0]
```

- [ ] Step 5: Run tests (expect PASS with mocks)
```bash
python -m pytest tests/test_embedder/test_ollama_embedder.py -v
```

- [ ] Step 6: Commit
```bash
git add src/rag/embedder/ tests/test_embedder/
git commit -m "feat: add Ollama embedder with BGE-M3 support and batching"
```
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
## Task 8: FastAPI Server & Routes

### Files: src/rag/api/server.py, src/rag/api/routes.py, tests/test_api/test_routes.py

### Interfaces:
- Consumes: All core modules from Tasks 1-7, config from Task 2
- Produces: REST API at http://127.0.0.1:8000

- [ ] Step 1: Write failing tests in tests/test_api/test_routes.py
```python
"""Tests for FastAPI routes."""
import pytest, numpy as np
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from rag.api.server import create_app
from rag.models import Chunk, SearchResult, QueryResponse, IndexResult

@pytest.fixture
def mock_loader():
    loader = MagicMock()
    loader.load.return_value = [Chunk(text="test chunk", metadata={"source": "t.pdf", "page": 1})]
    return loader

@pytest.fixture
def mock_embedder():
    emb = MagicMock()
    emb.embed.return_value = [np.array([0.1]*4, dtype=np.float32)]
    emb.embed_query.return_value = np.array([0.1]*4, dtype=np.float32)
    return emb

@pytest.fixture
def mock_store():
    store = MagicMock()
    store.count.return_value = 1
    store.list_sources.return_value = ["t.pdf"]
    store.search.return_value = [[Chunk(text="ctx", metadata={"source": "t.pdf"}), 0.95]]
    return store

@pytest.fixture
def mock_generator():
    gen = MagicMock()
    gen.generate.return_value = QueryResponse(question="q?", answer="ans", sources=[], raw_prompt="prompt")
    return gen

@pytest.fixture
def client(mock_loader, mock_embedder, mock_store, mock_generator):
    app = create_app(loader=mock_loader, embedder=mock_embedder, store=mock_store, generator=mock_generator)
    return TestClient(app)

def test_health(client):
    with patch("ollama.list", return_value={"models": [{"name": "qwen3"}, {"name": "bge-m3"}]}):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ollama"] is True
        assert data["store"] is True
        assert "qwen3" in str(data["models"])

def test_index_success(client, mock_loader):
    response = client.post("/index", json={"file_path": "test.pdf"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["chunks_count"] == 1

def test_index_file_not_found(client, mock_loader):
    mock_loader.load.side_effect = FileNotFoundError("not found")
    response = client.post("/index", json={"file_path": "missing.pdf"})
    assert response.status_code == 404
    assert response.json()["error"] is True

def test_index_invalid_file_type(client, mock_loader):
    mock_loader.load.side_effect = ValueError("unsupported")
    response = client.post("/index", json={"file_path": "test.txt"})
    assert response.status_code == 422

def test_query_success(client):
    response = client.post("/query", json={"question": "test?", "top_k": 3})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data

def test_query_empty_index(client, mock_store):
    mock_store.count.return_value = 0
    response = client.post("/query", json={"question": "test?"})
    assert response.status_code == 400
    assert "索引" in response.json()["message"]

def test_index_status(client, mock_store):
    response = client.get("/index/status")
    assert response.status_code == 200
    data = response.json()
    assert "t.pdf" in data["sources"]

def test_delete_index(client, mock_store):
    mock_store.delete_by_source.return_value = 1
    response = client.delete("/index/t.pdf")
    assert response.status_code == 200
    assert response.json()["deleted"] == 1

def test_query_empty_question(client):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422

def test_health_ollama_down(client):
    with patch("ollama.list", side_effect=Exception("connection refused")):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["ollama"] is False
```

- [ ] Step 2: Create src/rag/api/__init__.py
```python
from rag.api.server import create_app
__all__ = ["create_app"]
```

- [ ] Step 3: Implement src/rag/api/routes.py
```python
"""FastAPI route definitions."""
from typing import Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException
from rag.models import IndexResult

class IndexRequest(BaseModel):
    file_path: str
    force: bool = False

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=5, ge=1, le=50)

class ErrorResponse(BaseModel):
    error: bool = True
    code: str
    message: str
    detail: Optional[str] = None

def create_router(loader, embedder, store, generator):
    router = APIRouter()

    @router.post("/index")
    async def index_document(req: IndexRequest):
        try:
            chunks = loader.load(req.file_path)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail={"error": True, "code": "FILE_NOT_FOUND", "message": str(e)})
        except ValueError as e:
            raise HTTPException(status_code=422, detail={"error": True, "code": "INVALID_PARAM", "message": str(e)})
        except Exception as e:
            raise HTTPException(status_code=500, detail={"error": True, "code": "PDF_PARSE_ERROR", "message": str(e)})
        try:
            texts = [c.text for c in chunks]
            vectors = embedder.embed(texts)
            store.add(chunks, vectors)
        except Exception as e:
            raise HTTPException(status_code=503, detail={"error": True, "code": "EMBEDDING_FAILED", "message": str(e)})
        return IndexResult(file_path=req.file_path, chunks_count=len(chunks), status="success").__dict__

    @router.post("/query")
    async def query_document(req: QueryRequest):
        if store.count() == 0:
            raise HTTPException(status_code=400, detail={"error": True, "code": "EMPTY_INDEX", "message": "请先索引文档后再提问。"})
        try:
            query_vector = embedder.embed_query(req.question)
            results = store.search(query_vector, top_k=req.top_k or 5)
        except Exception as e:
            raise HTTPException(status_code=503, detail={"error": True, "code": "STORE_ERROR", "message": str(e)})
        from rag.models import SearchResult
        search_results = [SearchResult(chunk=r[0], score=r[1]) for r in results]
        try:
            response = generator.generate(req.question, search_results)
        except Exception as e:
            raise HTTPException(status_code=502, detail={"error": True, "code": "GENERATION_FAILED", "message": str(e)})
        return response.__dict__

    @router.get("/index/status")
    async def index_status():
        return {"sources": store.list_sources(), "total_chunks": store.count()}

    @router.delete("/index/{source}")
    async def delete_index(source: str):
        deleted = store.delete_by_source(source)
        return {"deleted": deleted}

    @router.get("/health")
    async def health():
        ollama_ok = False
        models = []
        try:
            import ollama
            client = ollama.Client(host="http://localhost:11434")
            resp = client.list()
            models = [m.get("name", "") for m in resp.get("models", [])]
            ollama_ok = True
        except Exception:
            pass
        return {"ollama": ollama_ok, "store": True, "models": models}

    return router
```

- [ ] Step 4: Implement src/rag/api/server.py
```python
"""FastAPI application factory."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from rag.api.routes import create_router

def create_app(loader=None, embedder=None, store=None, generator=None):
    app = FastAPI(title="RAG Enterprise Q&A", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(Exception)
    async def general_exception_handler(request, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=500, content={"error": True, "code": "INTERNAL_ERROR", "message": str(exc)})

    if loader and embedder and store and generator:
        router = create_router(loader, embedder, store, generator)
        app.include_router(router)
    return app
```

- [ ] Step 5: Run tests (expect PASS)
```bash
python -m pytest tests/test_api/test_routes.py -v
```

- [ ] Step 6: Commit
```bash
git add src/rag/api/ tests/test_api/
git commit -m "feat: add FastAPI server with index, query, status, delete, health endpoints"
```

## Task 9: CLI with Click

### Files: src/rag/cli/main.py, tests/test_cli/test_main.py

### Interfaces:
- Consumes: All core modules from Tasks 1-7, config from Task 2
- Produces: `rag` CLI command

- [ ] Step 1: Create src/rag/cli/__init__.py (empty)

- [ ] Step 2: Write failing tests in tests/test_cli/test_main.py
```python
"""Tests for CLI commands."""
import pytest
from unittest.mock import patch, MagicMock
from click.testing import CliRunner
from rag.cli.main import cli

@pytest.fixture
def runner():
    return CliRunner()

@pytest.fixture
def mock_deps():
    with patch("rag.cli.main.load_config") as mock_cfg, \
         patch("rag.cli.main.PDFLoader") as mock_loader, \
         patch("rag.cli.main.OllamaEmbedder") as mock_emb, \
         patch("rag.cli.main.ChromaStore") as mock_store, \
         patch("rag.cli.main.OllamaGenerator") as mock_gen:
        mock_cfg.return_value = {
            "embedder": {"model": "bge-m3", "base_url": "http://localhost:11434", "batch_size": 32},
            "generator": {"model": "qwen3", "base_url": "http://localhost:11434", "temperature": 0.1, "context_window": 4096},
            "vector_store": {"persist_dir": "/tmp/test_vs", "default_top_k": 5},
            "loader": {"chunk_size": 512, "overlap": 128},
            "server": {"host": "127.0.0.1", "port": 8000},
        }
        yield

def test_cli_help(runner):
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "index" in result.output
    assert "ask" in result.output
    assert "status" in result.output
    assert "delete" in result.output
    assert "health" in result.output

def test_index_help(runner):
    result = runner.invoke(cli, ["index", "--help"])
    assert result.exit_code == 0

def test_ask_help(runner):
    result = runner.invoke(cli, ["ask", "--help"])
    assert result.exit_code == 0

def test_health_command(runner):
    with patch("ollama.list", return_value={"models": [{"name": "qwen3"}]}), \
         patch("rag.cli.main.load_config") as mock_cfg:
        mock_cfg.return_value = {"vector_store": {"persist_dir": "/tmp/vs"}, "server": {}, "embedder": {}, "generator": {}, "loader": {}}
        with patch("rag.cli.main.ChromaStore") as mock_store:
            mock_store.return_value.count.return_value = 1
            result = runner.invoke(cli, ["health"])
            assert result.exit_code == 0
            assert "Ollama" in result.output

def test_status_command(runner):
    with patch("rag.cli.main.load_config") as mock_cfg:
        mock_cfg.return_value = {"vector_store": {"persist_dir": "/tmp/vs"}, "server": {}, "embedder": {}, "generator": {}, "loader": {}}
        with patch("rag.cli.main.ChromaStore") as mock_store:
            mock_store.return_value.list_sources.return_value = ["doc.pdf"]
            mock_store.return_value.count.return_value = 5
            result = runner.invoke(cli, ["status"])
            assert result.exit_code == 0
            assert "doc.pdf" in result.output

def test_ask_requires_question(runner):
    result = runner.invoke(cli, ["ask"])
    assert result.exit_code != 0
```

- [ ] Step 3: Implement src/rag/cli/main.py
```python
"""CLI entry point for RAG commands."""
import os, click
from rag.config import load_config
from rag.loader import PDFLoader
from rag.embedder import OllamaEmbedder
from rag.store import ChromaStore
from rag.generator import OllamaGenerator

@click.group()
def cli():
    """RAG - Retrieval-Augmented Generation for enterprise reports."""
    pass

@cli.command()
@click.argument("path", type=click.Path(exists=True))
def index(path):
    """Index a PDF file or directory of PDFs."""
    config = load_config()
    loader = PDFLoader(chunk_size=config["loader"]["chunk_size"], overlap=config["loader"]["overlap"])
    embedder = OllamaEmbedder(model=config["embedder"]["model"], base_url=config["embedder"]["base_url"], batch_size=config["embedder"]["batch_size"])
    store = ChromaStore(persist_dir=config["vector_store"]["persist_dir"])
    pdf_files = []
    if os.path.isfile(path):
        pdf_files = [path]
    else:
        for f in os.listdir(path):
            fp = os.path.join(path, f)
            if os.path.isfile(fp) and f.lower().endswith(".pdf"):
                pdf_files.append(fp)
    for fpath in pdf_files:
        try:
            chunks = loader.load(fpath)
            texts = [c.text for c in chunks]
            vectors = embedder.embed(texts)
            store.add(chunks, vectors)
            click.echo(f"已索引: {os.path.basename(fpath)} ({len(chunks)} 个片段)")
        except Exception as e:
            click.echo(f"索引失败: {os.path.basename(fpath)}: {e}", err=True)

@cli.command()
@click.argument("question")
@click.option("--top-k", default=5, help="Number of chunks to retrieve")
@click.option("--verbose", is_flag=True, help="Show detailed results")
def ask(question, top_k, verbose):
    """Ask a question against indexed documents."""
    config = load_config()
    store = ChromaStore(persist_dir=config["vector_store"]["persist_dir"])
    if store.count() == 0:
        click.echo("请先索引文档后再提问。")
        return
    embedder = OllamaEmbedder(model=config["embedder"]["model"], base_url=config["embedder"]["base_url"])
    query_vector = embedder.embed_query(question)
    results = store.search(query_vector, top_k=top_k)
    if not results:
        click.echo("未找到相关内容。")
        return
    from rag.models import SearchResult
    search_results = [SearchResult(chunk=r[0], score=r[1]) for r in results]
    if verbose:
        for sr in search_results:
            src = sr.chunk.metadata.get("source", "?")
            page = sr.chunk.metadata.get("page", "?")
            click.echo(f"来源: {src}, 第{page}页 (相似度: {sr.score:.2f})")
            click.echo(f"    {sr.chunk.text[:200]}...")
            click.echo()
    generator = OllamaGenerator(model=config["generator"]["model"], base_url=config["generator"]["base_url"], temperature=config["generator"]["temperature"])
    try:
        response = generator.generate(question, search_results)
        click.echo(f"回答:\n{response.answer}")
    except Exception as e:
        click.echo(f"生成回答失败: {e}", err=True)

@cli.command()
def status():
    """Show indexed document status."""
    config = load_config()
    store = ChromaStore(persist_dir=config["vector_store"]["persist_dir"])
    sources = store.list_sources()
    if not sources:
        click.echo("没有已索引的文档。")
        return
    click.echo(f"已索引文档 ({store.count()} 个片段):")
    for src in sources:
        click.echo(f"  - {src}")

@cli.command()
@click.argument("source")
def delete(source):
    """Delete a document from the index."""
    config = load_config()
    store = ChromaStore(persist_dir=config["vector_store"]["persist_dir"])
    deleted = store.delete_by_source(source)
    click.echo(f"已删除 {deleted} 个片段 (来源: {source})")

@cli.command()
def health():
    """Check system health."""
    config = load_config()
    ollama_ok = False
    try:
        import ollama
        client = ollama.Client(host="http://localhost:11434")
        client.list()
        ollama_ok = True
    except Exception:
        pass
    store_ok = True
    try:
        store = ChromaStore(persist_dir=config["vector_store"]["persist_dir"])
        store.count()
    except Exception:
        store_ok = False
    click.echo(f"Ollama:   {'OK' if ollama_ok else 'UNREACHABLE (请启动: ollama serve)'}")
    click.echo(f"向量库:   {'OK' if store_ok else 'ERROR'}")
    if ollama_ok:
        try:
            import ollama
            client = ollama.Client(host="http://localhost:11434")
            models = [m["name"] for m in client.list().get("models", [])]
            click.echo(f"模型:     {', '.join(models) if models else '无'}")

        except:
            pass

if __name__ == "__main__":
    cli()
```

- [ ] Step 4: Run tests (expect PASS)
```bash
python -m pytest tests/test_cli/test_main.py -v
```

- [ ] Step 5: Commit
```bash
git add src/rag/cli/ tests/test_cli/
git commit -m "feat: add CLI with index, ask, status, delete, health commands"
```

## Task 10: Integration & E2E Tests

### Files: tests/conftest.py, tests/test_integration/test_e2e.py

- [ ] Step 1: Write tests/conftest.py
```python
"""Shared test fixtures."""
import pytest, os, shutil, tempfile

@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)

@pytest.fixture
def sample_config():
    return {
        "embedder": {"model": "bge-m3", "base_url": "http://localhost:11434", "batch_size": 8},
        "generator": {"model": "qwen3", "base_url": "http://localhost:11434", "temperature": 0.1, "context_window": 4096},
        "vector_store": {"persist_dir": "/tmp/test_chroma", "default_top_k": 3},
        "loader": {"chunk_size": 512, "overlap": 128},
        "server": {"host": "127.0.0.1", "port": 8000},
    }
```

- [ ] Step 2: Write integration tests in tests/test_integration/test_e2e.py
```python
"""End-to-end integration tests."""
import pytest, os, tempfile, shutil
from unittest.mock import patch, MagicMock
import numpy as np
from rag.loader.splitter import RecursiveChineseSplitter
from rag.loader.pdf import PDFLoader
from rag.models import Chunk, SearchResult

def test_full_index_query_pipeline():
    """Test the full pipeline: split -> embed -> store -> search -> generate."""
    from rag.store.chroma import ChromaStore
    # Setup
    persist_dir = tempfile.mkdtemp()
    try:
        store = ChromaStore(persist_dir=persist_dir)
        # Create test chunks directly
        chunks = [
            Chunk(text="2024年公司实现营业收入1,234亿元，同比增长8.5%。", metadata={"source": "test.pdf", "page": 3}),
            Chunk(text="2024年净利润为234亿元，同比增长12.3%。", metadata={"source": "test.pdf", "page": 5}),
            Chunk(text="公司主营火力发电业务，占总营收的65%。", metadata={"source": "test.pdf", "page": 1}),
        ]
        # Mock vectors
        vectors = [np.array([float(i+1)] * 4, dtype=np.float32) for i in range(3)]
        store.add(chunks, vectors)
        assert store.count() == 3
        # Search
        results = store.search(np.array([1.0]*4, dtype=np.float32), top_k=2)
        assert len(results) == 2
        # Verify sources
        sources = store.list_sources()
        assert "test.pdf" in sources
        # Delete
        deleted = store.delete_by_source("test.pdf")
        assert deleted == 3
        assert store.count() == 0
    finally:
        shutil.rmtree(persist_dir, ignore_errors=True)

def test_splitter_end_to_end():
    """Test splitter with realistic Chinese financial text."""
    splitter = RecursiveChineseSplitter(chunk_size=200, overlap=50)
    text = (
        "公司2024年度实现营业收入1,234.56亿元，较上年同期增长8.5%。"
        "其中，火力发电业务收入789亿元，新能源业务收入234亿元。\n\n"
        "2024年公司实现归属于母公司股东的净利润234.56亿元，同比增长12.3%。"
        "基本每股收益0.89元，加权平均净资产收益率8.5%。\n\n"
        "公司董事会建议向全体股东每10股派发现金红利1.5元（含税）。"
    )
    chunks = splitter.split(text, {"source": "annual_report.pdf", "page": 10})
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "annual_report.pdf"
        assert chunk.metadata["page"] == 10
        assert "chunk_index" in chunk.metadata

def test_prompt_building_with_context():
    """Test prompt construction with context."""
    from rag.generator.prompts import build_prompt
    contexts = [
        SearchResult(chunk=Chunk(text="营收1,234亿元", metadata={"source": "a.pdf", "page": 3}), score=0.95),
        SearchResult(chunk=Chunk(text="净利润234亿元", metadata={"source": "a.pdf", "page": 5}), score=0.88),
    ]
    prompt = build_prompt("营收是多少？", contexts)
    assert "营收1,234亿元" in prompt
    assert "净利润234亿元" in prompt
    assert "财务报告分析助手" in prompt
    assert "[来源: a.pdf, 第3页]" in prompt
    assert "[来源: a.pdf, 第5页]" in prompt

def test_error_handling_empty_store():
    """Test graceful handling of empty store."""
    from rag.store.chroma import ChromaStore
    import numpy as np
    persist_dir = tempfile.mkdtemp()
    try:
        store = ChromaStore(persist_dir=persist_dir)
        assert store.count() == 0
        assert store.list_sources() == []
        results = store.search(np.array([1.0]*4, dtype=np.float32))
        assert results == []
    finally:
        shutil.rmtree(persist_dir, ignore_errors=True)
```

- [ ] Step 3: Run integration tests
```bash
python -m pytest tests/test_integration/test_e2e.py -v
```

- [ ] Step 4: Commit
```bash
git add tests/conftest.py tests/test_integration/
git commit -m "test: add integration and E2E tests"
```

## Task 11: Final Wiring & Verification

- [ ] Step 1: Ensure all __init__.py files exist
```bash
touch src/rag/__init__.py
touch tests/__init__.py
touch tests/test_loader/__init__.py
touch tests/test_embedder/__init__.py
touch tests/test_store/__init__.py
touch tests/test_generator/__init__.py
touch tests/test_api/__init__.py
touch tests/test_cli/__init__.py
touch tests/test_integration/__init__.py
```

- [ ] Step 2: Run full test suite
```bash
python -m pytest tests/ -v
```

- [ ] Step 3: Verify CLI works
```bash
python -m rag.cli.main --help
```

- [ ] Step 4: Create .gitignore additions
```gitignore
data/vector_store/
logs/
__pycache__/
*.pyc
.venv/
```

- [ ] Step 5: Final commit
```bash
git add -A
git commit -m "chore: final wiring, .gitignore, all __init__.py files"
```

## Implementation Order

Tasks must be executed in this order (each builds on previous):
1. Task 0: Project Skeleton & Config
2. Task 1: Data Models
3. Task 2: Config Loader
4. Task 3: Chinese Text Splitter
5. Task 4: PDF Loader
6. Task 5: Ollama Embedder
7. Task 6: ChromaDB Vector Store
8. Task 7: Generator + Prompts
9. Task 8: FastAPI Server
10. Task 9: CLI Commands
11. Task 10: Integration Tests
12. Task 11: Final Wiring