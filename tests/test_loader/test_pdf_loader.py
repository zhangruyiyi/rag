"""Tests for PDFLoader."""
import pytest
from rag.loader.pdf import PDFLoader


@pytest.fixture
def loader():
    return PDFLoader(chunk_size=512, overlap=128)


def test_reject_non_pdf(loader):
    with pytest.raises(ValueError, match=".pdf"):
        loader.load("document.txt")


def test_load_nonexistent_file(loader):
    with pytest.raises(FileNotFoundError):
        loader.load("/nonexistent/file.pdf")
