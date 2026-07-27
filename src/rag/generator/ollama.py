"""Ollama-based answer generator using Qwen3."""
from typing import List
import ollama
from rag.generator.base import BaseGenerator
from rag.generator.prompts import build_prompt
from rag.models import SearchResult, QueryResponse


class OllamaGenerator(BaseGenerator):
    """Answer generator backed by an Ollama chat model (default: qwen3)."""

    def __init__(
        self,
        model: str = "qwen3",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        context_window: int = 4096,
    ):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.context_window = context_window
        self._client = ollama.Client(host=base_url)

    def generate(
        self, query: str, contexts: List[SearchResult]
    ) -> QueryResponse:
        """Generate an answer from the query and retrieved contexts.

        Raises:
            RuntimeError: If the LLM call fails.
        """
        prompt = build_prompt(query, contexts, max_tokens=self.context_window)

        try:
            response = self._client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": self.temperature},
            )
            answer = response["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"生成回答失败: {e}")

        return QueryResponse(
            question=query,
            answer=answer,
            sources=contexts,
            raw_prompt=prompt,
        )
