# RAG 企业报告智能问答系统 — 设计文档

> 版本: 1.0 | 日期: 2026-07-27 | 状态: 设计中

---

## 1. 概述

### 1.1 项目目标

构建一个基于 RAG (Retrieval-Augmented Generation) 的企业报告智能问答系统。面向中文企业年报/研报 PDF，支持本地化部署，所有数据处理和模型推理在本地完成。

### 1.2 核心用例

1. **索引文档**：用户将 PDF 放入 `data/` 目录，执行索引命令，系统解析 PDF → 分块 → 向量化 → 持久化存储
2. **问答查询**：用户通过 CLI 或 API 提交自然语言问题，系统检索相关文档片段 → 调用 LLM 生成带引用的答案
3. **索引管理**：查看已索引文档列表、删除指定文档索引

### 1.3 技术约束

- 仅使用 Ollama 本地模型（BGE-M3 embedding + Qwen3 生成）
- 所有数据不出本机
- Python 3.11+，Windows/Linux/macOS 跨平台

### 1.4 非目标 (Phase 1)

- 多轮对话
- 用户认证/权限
- Web UI (Streamlit/Gradio)
- 多模态（图片/表格特殊处理）
- 增量索引

---

## 2. 项目宪法

详见 [constitution.md](constitution.md)，核心原则：

1. **本地优先** — 所有数据和推理本地完成
2. **中文原生** — 分块/Embedding/生成面向中文优化
3. **模块解耦** — 四个核心模块通过抽象基类通信，独立可替换
4. **可观测与可复现** — 每次查询完整可追溯，结果可复现
5. **渐进式复杂度** — Phase 1 只做 MVP，不过度设计

---

## 3. 系统架构

### 3.1 架构图

```
┌─────────────────────────────────────────────────────┐
│                    CLI (click)                       │
│              query / index / status                  │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│                  FastAPI Server                      │
│           POST /query   POST /index                  │
│           GET  /status  GET  /health                 │
└──────────────────────┬──────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
┌───────────┐  ┌───────────┐  ┌──────────────┐
│  Loader   │  │ Embedder  │  │  Generator    │
│ PDF→Chunks│  │ BGE-M3    │  │  Qwen3/Ollama │
└─────┬─────┘  └─────┬─────┘  └──────┬───────┘
      │              │              │
      └──────┬───────┘              │
             ▼                      │
    ┌────────────────┐              │
    │  Vector Store  │──────────────┘
    │ ChromaDB/FAISS │   检索结果 → prompt
    └────────────────┘
```

### 3.2 模块职责

| 模块 | 职责 | 输入 | 输出 |
|------|------|------|------|
| Loader | PDF 解析、中文分块、元数据提取 | PDF 文件路径 | `List[Chunk]` |
| Embedder | 文本列表 → 向量列表（BGE-M3 via Ollama） | `List[str]` | `List[ndarray]` |
| VectorStore | 向量持久化、相似度检索 | Chunks + Vectors | Top-K (Chunk, score) |
| Generator | 构建 prompt、调用 Qwen3、解析响应 | Query + Context | Answer + Sources |
| Server | 请求编排、参数校验、错误处理 | HTTP Request | HTTP Response |
| CLI | 命令行入口、结果格式化 | 命令行参数 | 终端输出 |

### 3.3 数据流

**索引阶段**：
```
PDF → Loader.parse() → List[Chunk]
List[Chunk] → Embedder.embed() → List[ndarray]
List[Chunk] + List[ndarray] → VectorStore.add() → 持久化
```

**查询阶段**：
```
Query → Embedder.embed() → Query Vector
Query Vector → VectorStore.search(k) → Top-K (Chunk, score)
Query + Top-K Chunks → Generator.generate() → Answer + Sources
```

---

## 4. 模块详细设计

### 4.1 数据模型 (models.py)

```python
@dataclass
class Chunk:
    text: str
    metadata: dict        # {source, page, chunk_index}
    chunk_id: str         # uuid

@dataclass
class SearchResult:
    chunk: Chunk
    score: float

@dataclass
class QueryResponse:
    question: str
    answer: str
    sources: List[SearchResult]
    raw_prompt: str       # 可观测性

@dataclass
class IndexResult:
    file_path: str
    chunks_count: int
    status: str           # "success" | "partial" | "failed"
    error_message: str | None
```

### 4.2 Loader

**PDF 解析**：pdfplumber 作为主解析器，保留页面编号和文本位置。

**中文分块策略 (RecursiveChineseSplitter)**：
1. 优先级分段：`\n\n` (段落) → `。！？` (句子结束) → `，；：` (子句) → 长度硬截断
2. 参数：chunk_size=512 tokens (~1000 中文字符)，overlap=128 tokens (~250 中文字符)
3. 每个 Chunk 携带元数据：source、page、chunk_index

**接口**：
```python
class BaseLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> List[Chunk]: ...

class PDFLoader(BaseLoader):
    def __init__(self, chunk_size: int = 512, overlap: int = 128): ...
```

### 4.3 Embedder

**模型**：BGE-M3 (Ollama)，输出维度 1024。
**批处理**：batch_size=32，一次请求多个文本。
**错误处理**：单条失败不影响批次，记录并返回 None 占位。

```python
class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[ndarray]: ...
    @abstractmethod
    def embed_query(self, query: str) -> ndarray: ...

class OllamaEmbedder(BaseEmbedder):
    def __init__(self, model: str = "bge-m3", base_url: str = "http://localhost:11434"): ...
```

### 4.4 VectorStore

**主选**：ChromaDB（持久化到 `data/vector_store/`，支持元数据过滤）。
**备选**：FAISS（轻量，但元数据管理需自己实现）。

```python
class BaseVectorStore(ABC):
    @abstractmethod
    def add(self, chunks: List[Chunk], vectors: List[ndarray]) -> None: ...
    @abstractmethod
    def search(self, query_vector: ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]: ...
    @abstractmethod
    def delete_by_source(self, source: str) -> int: ...
    @abstractmethod
    def list_sources(self) -> List[str]: ...
    @abstractmethod
    def count(self) -> int: ...

class ChromaStore(BaseVectorStore): ...
```

### 4.5 Generator

**模型**：Qwen3 (Ollama)。
**参数**：temperature=0.1，context_window=4096。

**Prompt 模板**：
```
你是一个专业的财务报告分析助手。请基于以下参考资料回答用户问题。

参考资料：
{context}

用户问题：{query}

要求：
1. 只使用参考资料中的信息回答
2. 如果参考资料不足以回答，明确说明
3. 引用具体文档和页码
4. 用中文回答，保持专业但易懂
```

**Context 窗口管理**：当 context 超出窗口时，按 score 倒序保留前 N 个 chunk，末尾截断并标注 `[上下文已截断，共省略 X 个参考片段]`。

```python
class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, contexts: List[SearchResult]) -> QueryResponse: ...

class OllamaGenerator(BaseGenerator):
    def __init__(self, model: str = "qwen3", base_url: str = "http://localhost:11434"): ...
```

---

## 5. API 设计

| 方法 | 路径 | 请求体 | 响应 |
|------|------|--------|------|
| POST | `/index` | `{file_path: str, force?: bool}` | `IndexResult` |
| GET | `/index/status` | — | `{sources: List[str], total_chunks: int}` |
| POST | `/query` | `{question: str, top_k?: int}` | `QueryResponse` |
| DELETE | `/index/{source}` | — | `{deleted: int}` |
| GET | `/health` | — | `{ollama: bool, store: bool, models: List[str]}` |

**错误响应格式**：
```json
{
  "error": true,
  "code": "ERROR_CODE",
  "message": "人类可读的错误描述",
  "detail": "技术细节（可选）"
}
```

---

## 6. CLI 设计

```bash
# 索引
rag index <file_or_dir>          # 索引文件或目录
rag index data/国电电力.pdf
rag index data/

# 查询
rag ask "<question>"             # 查询
rag ask "国电电力2024年营收是多少？"
rag ask "润本股份净利润" --top-k 8 --verbose

# 管理
rag status                        # 已索引文档 + chunk 数
rag delete <source>               # 按文件名删除索引
rag health                        # 检查 Ollama + 向量库状态
```

**输出格式** (verbose)：
```
📄 来源: 国电电力.pdf, 第3页 (相似度: 0.87)
    "2024年公司实现营业收入1,234亿元..."

📄 来源: 国电电力.pdf, 第5页 (相似度: 0.82)
    "..."

💬 回答:
2024年国电电力实现营业收入1,234亿元，同比增长8.5%...
```

---

## 7. 项目结构

```
rag/
├── config.yaml
├── pyproject.toml
├── requirements.txt
├── docs/superpowers/specs/
│   ├── constitution.md
│   └── 2026-07-27-rag-design.md
├── src/rag/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── loader/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── pdf.py
│   │   └── splitter.py
│   ├── embedder/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── ollama.py
│   ├── store/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── chroma.py
│   ├── generator/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── ollama.py
│   │   └── prompts.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── server.py
│   │   └── routes.py
│   └── cli/
│       ├── __init__.py
│       └── main.py
├── data/
│   ├── 国电电力.pdf
│   ├── 润本股份.pdf
│   └── vector_store/          # gitignore
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_loader/
    ├── test_embedder/
    ├── test_store/
    ├── test_generator/
    └── test_integration/
```

---

## 8. 配置设计 (config.yaml)

```yaml
# RAG 配置
embedder:
  model: "bge-m3"
  base_url: "http://localhost:11434"
  batch_size: 32

generator:
  model: "qwen3"
  base_url: "http://localhost:11434"
  temperature: 0.1
  context_window: 4096

vector_store:
  backend: "chroma"           # chroma | faiss
  persist_dir: "data/vector_store"
  default_top_k: 5

loader:
  chunk_size: 512
  overlap: 128
  supported_extensions: [".pdf"]

server:
  host: "127.0.0.1"
  port: 8000

logging:
  level: "INFO"
  file: "logs/rag.log"
```

---

## 9. 错误处理策略

| 场景 | HTTP 状态码 | 处理方式 |
|------|-------------|---------|
| Ollama 未启动 | 503 | 友好提示"请先启动 Ollama: ollama serve" |
| PDF 文件不存在 | 404 | 返回明确错误 + 路径 |
| PDF 无法解析 | 422 | 跳过该文件，返回部分成功 + 警告 |
| Embedding 超时 | 503 | 重试 2 次（间隔 1s），仍失败返回错误 |
| 查询时索引为空 | 400 | "请先索引文档"提示，不调用 LLM |
| LLM 返回空 | 502 | "模型未能生成回答，请重试" |
| 模型未安装 | 503 | 提示"请先执行: ollama pull <model>" |

---

## 10. 测试策略

### 10.1 测试金字塔

```
        ┌──────┐
        │ E2E  │  少量：完整索引→查询链路
        ├──────┤
        │ 集成  │  中等：Loader+Splitter、Store+Embedder
        ├──────┤
        │ 单元  │  大量：Splitter、Prompt、配置解析
        └──────┘
```

### 10.2 关键测试

| 模块 | 测试点 |
|------|--------|
| Splitter | 纯中文段落切分、混合中英文、空文本、超长单句 |
| PDFLoader | 正常 PDF、加密 PDF、扫描 PDF（期望报错）、页码正确性 |
| Embedder | 返回正确维度(1024)、空列表、超长文本、批量请求 |
| VectorStore | CRUD、按 source 删除、空库搜索、重复添加幂等 |
| Generator | Prompt 正确渲染、context 截断、LLM 返回空 |
| API | 200 正常、422 校验、503 Ollama 不可达 |
| CLI | 子命令、帮助文本、非零退出码 |

---

## 11. 错误码定义

| 错误码 | 说明 |
|--------|------|
| `OLLAMA_UNREACHABLE` | Ollama 服务不可达 |
| `MODEL_NOT_FOUND` | 指定模型未安装 |
| `FILE_NOT_FOUND` | PDF 文件不存在 |
| `PDF_PARSE_ERROR` | PDF 解析失败 |
| `EMBEDDING_FAILED` | 向量化失败 |
| `GENERATION_FAILED` | LLM 生成失败 |
| `STORE_ERROR` | 向量数据库错误 |
| `EMPTY_INDEX` | 索引为空 |
| `INVALID_PARAM` | 参数校验失败 |
| `INTERNAL_ERROR` | 未知内部错误 |

---

## 12. 依赖清单

```requirements.txt
pdfplumber>=0.10.0
chromadb>=0.4.0
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
click>=8.1.0
numpy>=1.26.0
ollama>=0.2.0
pydantic>=2.0.0
pyyaml>=6.0

# 测试
pytest>=8.0.0
pytest-asyncio>=0.23.0
httpx>=0.27.0          # FastAPI TestClient
```

---

## 附录 A. 项目实施顺序

1. 项目骨架 + 配置系统
2. 数据模型 (models.py)
3. Loader (PDF + Splitter)
4. Embedder (Ollama + BGE-M3)
5. VectorStore (ChromaDB)
6. Generator (Prompt + Qwen3)
7. API (FastAPI)
8. CLI (Click)
9. 集成测试 + 端到端测试
