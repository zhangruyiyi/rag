"""Core data models for the RAG system."""
from dataclasses import dataclass, field
from typing import List, Optional
import uuid


@dataclass
class Chunk:
    """A text chunk from a document, the basic retrieval unit."""
    text: str
    metadata: dict
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class SearchResult:
    """A search result pairing a chunk with its similarity score."""
    chunk: Chunk
    score: float


@dataclass
class QueryResponse:
    """Complete response to a user query."""
    question: str
    answer: str
    sources: List[SearchResult]
    raw_prompt: str = ""


@dataclass
class IndexResult:
    """Result of an indexing operation."""
    file_path: str
    chunks_count: int
    status: str  # "success" | "partial" | "failed"
    error_message: Optional[str] = None
