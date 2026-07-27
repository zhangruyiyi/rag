"""Abstract base class for document loaders."""
from abc import ABC, abstractmethod
from typing import List
from rag.models import Chunk


class BaseLoader(ABC):
    """Abstract base for document loaders.

    All loaders must implement `load` which takes a file path
    and returns a list of Chunks.
    """

    @abstractmethod
    def load(self, file_path: str) -> List[Chunk]:
        """Load and chunk a document.

        Args:
            file_path: Path to the document file.

        Returns:
            List of Chunk objects extracted from the document.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file type is not supported.
        """
        ...
