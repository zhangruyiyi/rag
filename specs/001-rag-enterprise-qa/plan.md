# Plan: RAG 企业报告智能问答系统

> **Spec**: [spec.md](./spec.md)
> **Status**: Ready
> **Created**: 2026-07-27

---

## Implementation Approach

12 tasks, executed sequentially. Each task follows TDD: write test → fail → implement → pass → commit. All modules expose abstract interfaces for swappability per the [constitution](../../memory/constitution.md).

## Task Sequence

| # | Task | Files | Spec Coverage |
|---|------|-------|---------------|
| 0 | Project Skeleton & Config | `config.yaml`, `pyproject.toml`, `requirements.txt`, `src/rag/__init__.py` | FR-6, NFR-5.3 |
| 1 | Data Models | `src/rag/models.py` | FR-1.6 |
| 2 | Config Loader | `src/rag/config.py` | FR-6.1-6.3 |
| 3 | Chinese Text Splitter | `src/rag/loader/splitter.py` | FR-2.1-2.5, NFR-2.1 |
| 4 | PDF Loader | `src/rag/loader/base.py`, `src/rag/loader/pdf.py` | FR-1.1-1.3 |
| 5 | Ollama Embedder | `src/rag/embedder/base.py`, `src/rag/embedder/ollama.py` | FR-3.1-3.4 |
| 6 | ChromaDB Vector Store | `src/rag/store/base.py`, `src/rag/store/chroma.py` | FR-4.1-4.6 |
| 7 | Generator + Prompts | `src/rag/generator/base.py`, `src/rag/generator/ollama.py`, `src/rag/generator/prompts.py` | FR-5.1-5.5 |
| 8 | FastAPI Server | `src/rag/api/server.py`, `src/rag/api/routes.py` | FR-8.1-8.3, US-4 |
| 9 | CLI Commands | `src/rag/cli/main.py` | FR-7.1-7.3, US-1,2,3,5 |
| 10 | Integration Tests | `tests/test_integration/test_e2e.py` | SC-1, SC-5, SC-6 |
| 11 | Final Wiring | `.gitignore`, `__init__.py` files | SC-1 |

## Key Design Decisions

- **ChromaDB over FAISS**: Built-in metadata filtering and persistence, avoids DIY metadata management
- **pdfplumber over pypdf**: Better table/text position preservation for future phases
- **Chinese-first splitter**: Custom RecursiveChineseSplitter with `\n\n` → `。！？` → `，；：` priority
- **Batched embedding**: 32 texts per Ollama call to reduce API overhead
- **L2 distance to similarity**: `1/(1+distance)` for intuitive score interpretation
- **Mock-based testing**: All external calls (Ollama) mocked in unit tests; real integration in e2e suite

## Full Plan

See `docs/superpowers/plans/2026-07-27-rag-implementation.md` for detailed step-by-step instructions with full code.

---

*Generated with [spec-kit](https://github.com/github/spec-kit) `/plan` phase.*
