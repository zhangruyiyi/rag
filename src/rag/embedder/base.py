"""Abstract base class for text embedders."""
from abc import ABC, abstractmethod
from typing import List
import numpy as np


class BaseEmbedder(ABC):
    """Abstract base for text embedding models.

    All embedders must implement `embed` (batch) and `embed_query` (single).
    """

    @abstractmethod
    def embed(self, texts: List[str]) -> List[np.ndarray]:
        """Embed a list of texts into vectors.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of numpy arrays, one per input text.
        """
        ...

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string.

        Args:
            query: The query text.

        Returns:
            Numpy array representing the query vector.
        """
        ...
