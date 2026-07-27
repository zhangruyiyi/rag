# RAG Implementation Plan - Part 1

> Tech Stack: Python 3.11+, Ollama (BGE-M3 + Qwen3), ChromaDB, pdfplumber, FastAPI, Click, pytest

## Global Constraints

- Python >= 3.11
- All model calls via Ollama localhost:11434 only, zero external API hard dependencies
- Must work offline (after model download)
- Chinese chunking: never split mid-sentence
- Four core modules must define abstract base classes
- All config in single config.yaml
- temperature=0.1 for deterministic output
- Phase 1: no multi-turn, no OCR, no hybrid search, no rerank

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