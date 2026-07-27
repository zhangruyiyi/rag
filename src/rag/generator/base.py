"""Abstract base class for answer generators."""
from abc import ABC, abstractmethod
from typing import List
from rag.models import SearchResult, QueryResponse


class BaseGenerator(ABC):
    """Abstract base for answer generation models.

    All generators must implement `generate` taking a query and
    retrieved contexts, returning a QueryResponse.
    """

    @abstractmethod
    def generate(
        self, query: str, contexts: List[SearchResult]
    ) -> QueryResponse:
        """Generate an answer based on query and retrieved contexts.

        Args:
            query: The user's question.
            contexts: Top-K retrieved search results.

        Returns:
            QueryResponse with answer, sources, and raw prompt.
        """
        ...
