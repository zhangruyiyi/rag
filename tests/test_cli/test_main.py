"""Tests for CLI commands."""
import pytest
from unittest.mock import patch
from click.testing import CliRunner
from rag.cli.main import cli


@pytest.fixture
def runner():
    return CliRunner()


def _mock_config():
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
            "persist_dir": "/tmp/test_vs",
            "default_top_k": 5,
        },
        "loader": {"chunk_size": 512, "overlap": 128},
        "server": {"host": "127.0.0.1", "port": 8000},
    }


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
    with patch(
        "ollama.list",
        return_value={"models": [{"name": "qwen3"}]},
    ), patch(
        "rag.cli.main.load_config", return_value=_mock_config()
    ), patch(
        "rag.cli.main.ChromaStore"
    ) as mock_store:
        mock_store.return_value.count.return_value = 1
        result = runner.invoke(cli, ["health"])
        assert result.exit_code == 0
        assert "OK" in result.output


def test_status_command(runner):
    with patch(
        "rag.cli.main.load_config", return_value=_mock_config()
    ), patch(
        "rag.cli.main.ChromaStore"
    ) as mock_store:
        mock_store.return_value.list_sources.return_value = [
            "doc.pdf"
        ]
        mock_store.return_value.count.return_value = 5
        result = runner.invoke(cli, ["status"])
        assert result.exit_code == 0
        assert "doc.pdf" in result.output


def test_ask_requires_question(runner):
    result = runner.invoke(cli, ["ask"])
    assert result.exit_code != 0


def test_ask_empty_store(runner):
    with patch(
        "rag.cli.main.load_config", return_value=_mock_config()
    ), patch(
        "rag.cli.main.ChromaStore"
    ) as mock_store:
        mock_store.return_value.count.return_value = 0
        result = runner.invoke(cli, ["ask", "test question"])
        assert result.exit_code == 0
        assert "请先索引" in result.output
