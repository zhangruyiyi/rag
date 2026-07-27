"""Abstract base class for vector stores."""
from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np
from rag.models import Chunk


class BaseVectorStore(ABC):
    """Abstract base for vector storage and retrieval."""

    @abstractmethod
    def add(self, chunks: List[Chunk], vectors: List[np.ndarray]) -> None:
        """Add chunks with their vectors to the store."""
        ...

    @abstractmethod
    def search(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        """Search for top_k most similar chunks.

        Returns:
            List of (Chunk, similarity_score) pairs, ordered by score descending.
        """
        ...

    @abstractmethod
    def delete_by_source(self, source: str) -> int:
        """Delete all chunks from a source document.

        Returns:
            Number of chunks deleted.
        """
        ...

    @abstractmethod
    def list_sources(self) -> List[str]:
        """List all unique source document names."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Return total number of chunks in the store."""
        ...
