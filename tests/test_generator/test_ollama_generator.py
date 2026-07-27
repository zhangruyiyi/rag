"""Tests for OllamaGenerator and prompt building."""
import pytest
from unittest.mock import patch, MagicMock
from rag.generator.ollama import OllamaGenerator
from rag.generator.prompts import build_prompt
from rag.models import Chunk, SearchResult


@pytest.fixture
def generator():
    with patch("rag.generator.ollama.ollama.Client"):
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
    assert "[来源: test.pdf, 第1页]" in prompt


def test_build_prompt_truncates_long_context():
    contexts = [make_sr("x" * 10000)]
    prompt = build_prompt("test", contexts, max_tokens=10)
    assert "上下文已截断" in prompt


def test_generate_returns_query_response(generator):
    mock_response = {
        "message": {"content": "2024年营收为100亿元（来源：第1页）。"}
    }
    contexts = [make_sr("2024年营收100亿元")]
    generator._client.chat = MagicMock(return_value=mock_response)
    result = generator.generate("营收多少？", contexts)
    assert result.question == "营收多少？"
    assert "100亿元" in result.answer
    assert len(result.sources) == 1
    assert result.raw_prompt


def test_generate_empty_contexts(generator):
    mock_response = {
        "message": {"content": "没有足够的信息来回答这个问题。"}
    }
    generator._client.chat = MagicMock(return_value=mock_response)
    result = generator.generate("test question", [])
    assert result.answer
    assert result.sources == []


def test_generate_handles_llm_error(generator):
    generator._client.chat = MagicMock(side_effect=Exception("Connection refused"))
    with pytest.raises(RuntimeError, match="生成回答失败"):
        generator.generate("test", [make_sr("context")])
