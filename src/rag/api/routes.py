"""FastAPI route definitions."""
import os
import shutil
from typing import Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, UploadFile, File
from rag.models import IndexResult, SearchResult


class IndexRequest(BaseModel):
    file_path: str
    force: bool = False


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=5, ge=1, le=50)


def create_router(loader, embedder, store, generator):
    """Create an APIRouter with all RAG endpoints.

    Args:
        loader: BaseLoader instance.
        embedder: BaseEmbedder instance.
        store: BaseVectorStore instance.
        generator: BaseGenerator instance.

    Returns:
        APIRouter with all routes registered.
    """
    router = APIRouter()

    @router.post("/index")
    async def index_document(req: IndexRequest):
        import os
        path = req.file_path
        all_chunks = []

        # Determine files to process
        if os.path.isdir(path):
            pdf_files = []
            for f in os.listdir(path):
                fp = os.path.join(path, f)
                if os.path.isfile(fp) and f.lower().endswith(".pdf"):
                    pdf_files.append(fp)
            if not pdf_files:
                raise HTTPException(
                    status_code=404,
                    detail={"error": True, "code": "FILE_NOT_FOUND", "message": f"No PDF files found in {path}"},
                )
        else:
            pdf_files = [path]

        errors = []
        for fp in pdf_files:
            try:
                chunks = loader.load(fp)
                texts = [c.text for c in chunks]
                vectors = embedder.embed(texts)
                store.add(chunks, vectors)
                all_chunks.extend(chunks)
            except FileNotFoundError as e:
                errors.append(str(e))
            except ValueError as e:
                errors.append(str(e))
            except Exception as e:
                errors.append(f"{os.path.basename(fp)}: {e}")

        if not all_chunks and errors:
            raise HTTPException(
                status_code=500,
                detail={"error": True, "code": "PDF_PARSE_ERROR", "message": "; ".join(errors)},
            )
        if not all_chunks and not errors:
            raise HTTPException(
                status_code=404,
                detail={"error": True, "code": "FILE_NOT_FOUND", "message": f"No PDF files found at {path}"},
            )

        return IndexResult(
            file_path=path,
            chunks_count=len(all_chunks),
            status="partial" if errors else "success",
            error_message="; ".join(errors) if errors else None,
        ).__dict__

    @router.post("/query")
    async def query_document(req: QueryRequest):
        if store.count() == 0:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": True,
                    "code": "EMPTY_INDEX",
                    "message": "请先索引文档后再提问。",
                },
            )

        try:
            query_vector = embedder.embed_query(req.question)
            results = store.search(query_vector, top_k=req.top_k or 5)
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": True,
                    "code": "STORE_ERROR",
                    "message": str(e),
                },
            )

        search_results = [
            SearchResult(chunk=r[0], score=r[1]) for r in results
        ]

        try:
            response = generator.generate(req.question, search_results)
        except Exception as e:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": True,
                    "code": "GENERATION_FAILED",
                    "message": str(e),
                },
            )

        return response.__dict__

    @router.get("/index/status")
    async def index_status():
        return {
            "sources": store.list_sources(),
            "total_chunks": store.count(),
        }

    @router.delete("/index/{source}")
    async def delete_index(source: str):
        deleted = store.delete_by_source(source)
        return {"deleted": deleted}

    @router.get("/health")
    async def health():
        ollama_ok = False
        models = []
        try:
            import ollama

            client = ollama.Client(host="http://localhost:11434")
            resp = client.list()
            models = [
                m.get("name", "") for m in resp.get("models", [])
            ]
            ollama_ok = True
        except Exception:
            pass

        return {
            "ollama": ollama_ok,
            "store": True,
            "models": models,
        }

    @router.post("/upload")
    async def upload_pdf(file: UploadFile = File(...)):
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=422,
                detail={"error": True, "code": "INVALID_PARAM", "message": "只支持 PDF 文件"},
            )
        os.makedirs("data", exist_ok=True)
        file_path = os.path.join("data", file.filename)
        try:
            with open(file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail={"error": True, "code": "INTERNAL_ERROR", "message": f"文件保存失败: {e}"},
            )
        try:
            chunks = loader.load(file_path)
            texts = [c.text for c in chunks]
            vectors = embedder.embed(texts)
            store.add(chunks, vectors)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail={"error": True, "code": "PDF_PARSE_ERROR", "message": str(e)},
            )
        return IndexResult(
            file_path=file.filename,
            chunks_count=len(chunks),
            status="success",
        ).__dict__

    return router
