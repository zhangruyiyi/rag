#!/usr/bin/env python
"""Start the RAG web server with all modules wired up."""
import sys
import os

# Ensure we can import rag
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from rag.config import load_config
from rag.loader import PDFLoader
from rag.embedder import OllamaEmbedder
from rag.store import ChromaStore
from rag.generator import OllamaGenerator
from rag.api.server import create_app
import uvicorn


def main():
    print("Loading config...")
    config = load_config()

    print("Initializing modules...")
    loader = PDFLoader(
        chunk_size=config["loader"]["chunk_size"],
        overlap=config["loader"]["overlap"],
    )
    embedder = OllamaEmbedder(
        model=config["embedder"]["model"],
        base_url=config["embedder"]["base_url"],
        batch_size=config["embedder"]["batch_size"],
    )
    store = ChromaStore(persist_dir=config["vector_store"]["persist_dir"])
    generator = OllamaGenerator(
        model=config["generator"]["model"],
        base_url=config["generator"]["base_url"],
        temperature=config["generator"]["temperature"],
        context_window=config["generator"]["context_window"],
    )

    print(f"Embedder: {config['embedder']['model']}")
    print(f"Generator: {config['generator']['model']}")
    print(f"Vector store: {config['vector_store']['persist_dir']}")

    app = create_app(loader, embedder, store, generator)

    host = config["server"]["host"]
    port = config["server"]["port"]
    print(f"\nStarting server at http://{host}:{port}")
    print("Open http://127.0.0.1:8000 in your browser\n")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
