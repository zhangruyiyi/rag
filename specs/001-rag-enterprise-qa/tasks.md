# Tasks: RAG 企业报告智能问答

**Input**: Design documents from `/specs/001-rag-enterprise-qa/`

**Prerequisites**: plan.md (required), spec.md (required)

**Status**: ✅ ALL COMPLETE (45/45 tests passing)

---

## Phase 1: Setup (Shared Infrastructure)

- [x] T001 Create project skeleton: `pyproject.toml`, `requirements.txt`, `config.yaml`, `src/rag/__init__.py`
- [x] T002 [P] Create `.gitignore` with Python patterns (__pycache__, .venv, data/vector_store/, logs/)

## Phase 2: Foundational (Blocking Prerequisites)

- [x] T003 Create data models in `src/rag/models.py` (Chunk, SearchResult, QueryResponse, IndexResult)
- [x] T004 Create config loader in `src/rag/config.py` (YAML loading with defaults, deep merge)
- [x] T005 [P] Create `tests/conftest.py` with shared fixtures (temp_dir, sample_config)
- [x] T006 [P] Create all `__init__.py` files for package structure under `src/rag/`

## Phase 3: User Story 1 - 索引 PDF 文档 (Priority: P1) 🎯 MVP

- [x] T007 [US1] Create `src/rag/loader/base.py` (BaseLoader ABC with abstract `load` method)
- [x] T008 [US1] Create `src/rag/loader/splitter.py` (RecursiveChineseSplitter)
- [x] T009 [US1] Create `src/rag/loader/pdf.py` (PDFLoader using pdfplumber + splitter)
- [x] T010 [US1] Create `tests/test_loader/test_splitter.py` (7 tests)
- [x] T011 [US1] Create `tests/test_loader/test_pdf_loader.py` (2 tests)

## Phase 4: User Story 2 - 自然语言查询 (Priority: P1) 🎯 MVP

- [x] T012 [US2] Create `src/rag/embedder/base.py` (BaseEmbedder ABC)
- [x] T013 [US2] Create `src/rag/embedder/ollama.py` (OllamaEmbedder: batch embed)
- [x] T014 [US2] Create `src/rag/store/base.py` (BaseVectorStore ABC)
- [x] T015 [US2] Create `src/rag/store/chroma.py` (ChromaStore: persist, search, delete)
- [x] T016 [US2] Create `src/rag/generator/prompts.py` (Chinese prompt template)
- [x] T017 [US2] Create `src/rag/generator/base.py` (BaseGenerator ABC)
- [x] T018 [US2] Create `src/rag/generator/ollama.py` (OllamaGenerator: chat via Ollama)
- [x] T019 [P] [US2] Create `tests/test_embedder/test_ollama_embedder.py` (5 tests)
- [x] T020 [P] [US2] Create `tests/test_store/test_chroma_store.py` (5 tests)
- [x] T021 [P] [US2] Create `tests/test_generator/test_ollama_generator.py` (5 tests)

## Phase 5: User Story 3 - 索引管理 (Priority: P2)

- [x] T022 [US3] Create `src/rag/cli/main.py` with `status` and `delete` commands
- [x] T023 [P] [US3] Create `tests/test_cli/test_main.py` (7 tests)

## Phase 6: User Story 5 - 系统健康检查 (Priority: P3)

- [x] T024 [US5] Add `health` command to `src/rag/cli/main.py`
- [x] T025 [US5] Add `rag index` and `rag ask` commands to CLI

## Phase 7: User Story 4 - API 集成 (Priority: P2)

- [x] T026 [US4] Create `src/rag/api/routes.py` (5 endpoints)
- [x] T027 [US4] Create `src/rag/api/server.py` (FastAPI app factory)
- [x] T028 [P] [US4] Create `tests/test_api/test_routes.py` (8 tests)

## Phase 8: Polish & Cross-Cutting Concerns

- [x] T029 Create `tests/test_integration/test_e2e.py` (6 integration tests)
- [x] T030 Verify all tests pass: ✅ 45 passed, 0 failed
