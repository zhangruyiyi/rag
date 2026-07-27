"""Ollama-based text embedder using BGE-M3."""
from typing import List
import numpy as np
import ollama
from rag.embedder.base import BaseEmbedder


class OllamaEmbedder(BaseEmbedder):
    """Text embedder backed by an Ollama model (default: bge-m3).

    Supports batched embedding to reduce API call overhead.
    """

    def __init__(
        self,
        model: str = "bge-m3",
        base_url: str = "http://localhost:11434",
        batch_size: int = 32,
    ):
        self.model = model
        self.base_url = base_url
        self.batch_size = batch_size
        self._client = ollama.Client(host=base_url)

    def embed(self, texts: List[str]) -> List[np.ndarray]:
        """Embed a list of texts in batches."""
        if not texts:
            return []

        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._client.embed(model=self.model, input=batch)
            for emb in response["embeddings"]:
                all_embeddings.append(np.array(emb, dtype=np.float32))

        return all_embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string."""
        results = self.embed([query])
        return results[0]
