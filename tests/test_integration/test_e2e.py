"""End-to-end integration tests."""
import pytest
import numpy as np
import shutil
import tempfile
from rag.loader.splitter import RecursiveChineseSplitter
from rag.loader.pdf import PDFLoader
from rag.store.chroma import ChromaStore
from rag.models import Chunk, SearchResult


def test_full_index_query_pipeline():
    """Test the full pipeline: split -> store -> search -> delete."""
    persist_dir = tempfile.mkdtemp()
    try:
        store = ChromaStore(persist_dir=persist_dir)

        # Create test chunks directly
        chunks = [
            Chunk(
                text="2024年公司实现营业收入1,234亿元，同比增长8.5%。",
                metadata={"source": "test.pdf", "page": 3},
            ),
            Chunk(
                text="2024年净利润为234亿元，同比增长12.3%。",
                metadata={"source": "test.pdf", "page": 5},
            ),
            Chunk(
                text="公司主营火力发电业务，占总营收的65%。",
                metadata={"source": "test.pdf", "page": 1},
            ),
        ]

        # Mock vectors (4-dim for simple test)
        vectors = [
            np.array([float(i + 1)] * 4, dtype=np.float32)
            for i in range(3)
        ]
        store.add(chunks, vectors)
        assert store.count() == 3

        # Search
        results = store.search(
            np.array([1.0] * 4, dtype=np.float32), top_k=2
        )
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


def test_splitter_with_financial_text():
    """Test splitter with realistic Chinese financial text."""
    splitter = RecursiveChineseSplitter(chunk_size=200, overlap=50)
    text = (
        "公司2024年度实现营业收入1,234.56亿元，较上年同期增长8.5%。"
        "其中，火力发电业务收入789亿元，新能源业务收入234亿元。\n\n"
        "2024年公司实现归属于母公司股东的净利润234.56亿元，同比增长12.3%。"
        "基本每股收益0.89元，加权平均净资产收益率8.5%。\n\n"
        "公司董事会建议向全体股东每10股派发现金红利1.5元（含税）。"
    )
    chunks = splitter.split(
        text, {"source": "annual_report.pdf", "page": 10}
    )
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "annual_report.pdf"
        assert chunk.metadata["page"] == 10
        assert "chunk_index" in chunk.metadata


def test_prompt_building_with_context():
    """Test prompt construction with context including citations."""
    from rag.generator.prompts import build_prompt

    contexts = [
        SearchResult(
            chunk=Chunk(
                text="营收1,234亿元",
                metadata={"source": "a.pdf", "page": 3},
            ),
            score=0.95,
        ),
        SearchResult(
            chunk=Chunk(
                text="净利润234亿元",
                metadata={"source": "a.pdf", "page": 5},
            ),
            score=0.88,
        ),
    ]
    prompt = build_prompt("营收是多少？", contexts)
    assert "营收1,234亿元" in prompt
    assert "净利润234亿元" in prompt
    assert "财务报告分析助手" in prompt
    assert "[来源: a.pdf, 第3页]" in prompt
    assert "[来源: a.pdf, 第5页]" in prompt


def test_error_handling_empty_store():
    """Test graceful handling of empty store."""
    persist_dir = tempfile.mkdtemp()
    try:
        store = ChromaStore(persist_dir=persist_dir)
        assert store.count() == 0
        assert store.list_sources() == []
        results = store.search(
            np.array([1.0] * 4, dtype=np.float32)
        )
        assert results == []
    finally:
        shutil.rmtree(persist_dir, ignore_errors=True)


def test_pdf_loader_rejects_non_pdf():
    """Test PDFLoader rejects non-PDF files."""
    loader = PDFLoader()
    with pytest.raises(ValueError, match=".pdf"):
        loader.load("document.txt")


def test_pdf_loader_requires_existing_file():
    """Test PDFLoader requires existing file."""
    loader = PDFLoader()
    with pytest.raises(FileNotFoundError):
        loader.load("/nonexistent/file.pdf")
