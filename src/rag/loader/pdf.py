"""PDF document loader using pdfplumber."""
import os
from typing import List
from rag.loader.base import BaseLoader
from rag.loader.splitter import RecursiveChineseSplitter
from rag.models import Chunk


class PDFLoader(BaseLoader):
    """Load and chunk PDF documents with Chinese-aware splitting.

    Uses pdfplumber for text extraction (preserves page info) and
    RecursiveChineseSplitter for semantic chunking.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        self.splitter = RecursiveChineseSplitter(
            chunk_size=chunk_size, overlap=overlap
        )

    def load(self, file_path: str) -> List[Chunk]:
        """Load a PDF file and return its chunks.

        Args:
            file_path: Path to the .pdf file.

        Returns:
            List of Chunk objects with metadata (source, page, chunk_index).

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a PDF or has no extractable text.
        """
        if not file_path.lower().endswith(".pdf"):
            raise ValueError(
                f"Unsupported file type: {file_path}. Only .pdf files are supported."
            )
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        import pdfplumber

        all_chunks = []
        source = os.path.basename(file_path)

        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text()
                    if not text:
                        continue
                    meta = {"source": source, "page": page_num}
                    chunks = self.splitter.split(text, meta)
                    all_chunks.extend(chunks)
        except Exception as e:
            raise RuntimeError(f"Failed to parse PDF: {file_path}: {e}")

        if not all_chunks:
            raise ValueError(
                f"No extractable text found in {file_path}. "
                "OCR is not supported in this version."
            )

        return all_chunks
