"""ChromaDB-based vector store."""
import os
import uuid
from typing import List, Tuple
import numpy as np
import chromadb
from chromadb.config import Settings
from rag.store.base import BaseVectorStore
from rag.models import Chunk


class ChromaStore(BaseVectorStore):
    """Vector store backed by ChromaDB with local disk persistence."""

    def __init__(self, persist_dir: str = "data/vector_store"):
        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(name="rag_chunks")

    def add(self, chunks: List[Chunk], vectors: List[np.ndarray]) -> None:
        """Add chunks and their vectors to the store."""
        if not chunks:
            return

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {k: str(v) for k, v in c.metadata.items()} for c in chunks
        ]
        documents = [c.text for c in chunks]
        embeddings = [v.tolist() for v in vectors]

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        """Search for top_k most similar chunks."""
        if self._collection.count() == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                meta = {
                    k: v
                    for k, v in (results["metadatas"][0][i] or {}).items()
                }
                # Restore page as int
                if "page" in meta:
                    meta["page"] = int(meta["page"])
                chunk = Chunk(
                    text=results["documents"][0][i],
                    metadata=meta,
                )
                distance = results["distances"][0][i]
                score = 1.0 / (1.0 + distance)  # L2 → similarity
                chunks.append((chunk, float(score)))
        return chunks

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks from a source document."""
        count_before = self._collection.count()
        self._collection.delete(where={"source": source})
        return count_before - self._collection.count()

    def list_sources(self) -> List[str]:
        """List all unique source document names."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        sources = set()
        for meta in results["metadatas"]:
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)

    def count(self) -> int:
        """Return total number of chunks."""
        return self._collection.count()
