# RAG Implementation Plan - Part 4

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