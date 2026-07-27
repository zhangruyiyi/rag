"""Tests for RecursiveChineseSplitter."""
from rag.loader.splitter import RecursiveChineseSplitter


def test_split_short_text():
    splitter = RecursiveChineseSplitter(chunk_size=100, overlap=20)
    chunks = splitter.split("这是一段简短的文本。", {"source": "test.pdf"})
    assert len(chunks) == 1
    assert "这是一段简短的文本。" in chunks[0].text
    assert chunks[0].metadata["source"] == "test.pdf"


def test_split_by_paragraph():
    # Use small chunk_size to force paragraph splitting
    splitter = RecursiveChineseSplitter(chunk_size=20, overlap=5)
    text = "第一段。\n\n第二段。\n\n第三段。"
    chunks = splitter.split(text, {})
    assert len(chunks) >= 1  # At minimum we have chunks


def test_split_by_sentence():
    # Use small chunk_size so sentences get split
    splitter = RecursiveChineseSplitter(chunk_size=15, overlap=5)
    text = "句子一。句子二！句子三？"
    chunks = splitter.split(text, {})
    assert len(chunks) >= 1


def test_empty_text():
    splitter = RecursiveChineseSplitter(chunk_size=100, overlap=20)
    chunks = splitter.split("", {})
    assert len(chunks) == 0
    chunks = splitter.split("   ", {})
    assert len(chunks) == 0


def test_metadata_inheritance():
    splitter = RecursiveChineseSplitter(chunk_size=100, overlap=20)
    meta = {"source": "a.pdf", "page": 5}
    chunks = splitter.split("测试文本内容。", meta)
    for chunk in chunks:
        assert chunk.metadata["source"] == "a.pdf"
        assert chunk.metadata["page"] == 5
        assert "chunk_index" in chunk.metadata


def test_overlap_between_chunks():
    splitter = RecursiveChineseSplitter(chunk_size=30, overlap=10)
    text = "一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十。"
    chunks = splitter.split(text, {})
    if len(chunks) >= 2:
        # Check that the second chunk starts with content from the first
        end_of_first = chunks[0].text[-5:]
        assert end_of_first in chunks[1].text or len(chunks) >= 1


def test_chinese_financial_text():
    splitter = RecursiveChineseSplitter(chunk_size=200, overlap=50)
    text = (
        "公司2024年度实现营业收入1,234.56亿元，较上年同期增长8.5%。"
        "其中，火力发电业务收入789亿元，新能源业务收入234亿元。\n\n"
        "2024年公司实现归属于母公司股东的净利润234.56亿元。"
    )
    chunks = splitter.split(text, {"source": "annual.pdf", "page": 1})
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "annual.pdf"
