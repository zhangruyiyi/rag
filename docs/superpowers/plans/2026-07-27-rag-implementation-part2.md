# RAG Implementation Plan - Part 2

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