"""Chinese-aware recursive text splitter."""
import re
from typing import List
from rag.models import Chunk


class RecursiveChineseSplitter:
    """Split Chinese text into chunks on semantic boundaries.

    Priority: paragraph (\\n\\n) → sentence end (。！？) →
              clause (，；：) → whitespace → hard break.

    Chunk size is measured in characters (approx 2 chars per token for Chinese).
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._separators = [
            "\n\n",                     # paragraphs (actual newlines)
            r"(?<=[。！？])",            # sentence endings
            r"(?<=[，；：])",            # clause boundaries
            r"\s+",                     # whitespace
        ]

    def split(self, text: str, metadata: dict) -> List[Chunk]:
        """Split text into chunks, preserving metadata.

        Args:
            text: The raw text to split.
            metadata: Dict with at least 'source' and 'page' keys.

        Returns:
            List of Chunk objects with metadata and chunk_index attached.
        """
        if not text or not text.strip():
            return []

        # Phase 1: recursively split by separators
        segments = [text]
        for sep in self._separators:
            new_segments = []
            for seg in segments:
                if len(seg) <= self.chunk_size:
                    new_segments.append(seg)
                else:
                    parts = re.split(sep, seg)
                    new_segments.extend(p for p in parts if p)
            segments = new_segments

        # Phase 2: merge small segments and enforce max size
        chunks = self._merge_segments(segments)

        # Phase 3: attach metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata = dict(metadata)
            chunk.metadata["chunk_index"] = i
            # Add overlap from previous chunk
            if self.overlap > 0 and i > 0:
                prev_text = chunks[i - 1].text
                overlap_text = prev_text[-self.overlap:]
                chunk.text = overlap_text + chunk.text

        return chunks

    def _merge_segments(self, segments: List[str]) -> List[Chunk]:
        """Merge short segments together, enforce max chunk_size."""
        chunks = []
        current = ""
        for seg in segments:
            if len(current) + len(seg) <= self.chunk_size:
                current += seg
            else:
                if current:
                    chunks.append(Chunk(text=current, metadata={}))
                # If a single segment is longer than chunk_size,
                # hard-break it (last resort per constitution)
                if len(seg) > self.chunk_size:
                    current = seg[:self.chunk_size]
                else:
                    current = seg
        if current:
            chunks.append(Chunk(text=current, metadata={}))
        return chunks
