"""CLI entry point for RAG commands."""
import os
import click
from rag.config import load_config
from rag.loader import PDFLoader
from rag.embedder import OllamaEmbedder
from rag.store import ChromaStore
from rag.generator import OllamaGenerator


@click.group()
def cli():
    """RAG - Retrieval-Augmented Generation for enterprise reports."""
    pass


@cli.command()
@click.argument("path", type=click.Path(exists=True))
def index(path):
    """Index a PDF file or directory of PDFs."""
    config = load_config()
    loader_cfg = config["loader"]
    emb_cfg = config["embedder"]
    store_cfg = config["vector_store"]

    loader = PDFLoader(
        chunk_size=loader_cfg["chunk_size"],
        overlap=loader_cfg["overlap"],
    )
    embedder = OllamaEmbedder(
        model=emb_cfg["model"],
        base_url=emb_cfg["base_url"],
        batch_size=emb_cfg["batch_size"],
    )
    store = ChromaStore(persist_dir=store_cfg["persist_dir"])

    pdf_files = []
    if os.path.isfile(path):
        pdf_files = [path]
    else:
        for f in os.listdir(path):
            fp = os.path.join(path, f)
            if os.path.isfile(fp) and f.lower().endswith(".pdf"):
                pdf_files.append(fp)

    if not pdf_files:
        click.echo("未找到 PDF 文件。")
        return

    for fpath in pdf_files:
        try:
            chunks = loader.load(fpath)
            texts = [c.text for c in chunks]
            vectors = embedder.embed(texts)
            store.add(chunks, vectors)
            click.echo(
                f"已索引: {os.path.basename(fpath)} ({len(chunks)} 个片段)"
            )
        except Exception as e:
            click.echo(
                f"索引失败: {os.path.basename(fpath)}: {e}", err=True
            )


@cli.command()
@click.argument("question")
@click.option("--top-k", default=5, help="Number of chunks to retrieve")
@click.option(
    "--verbose", is_flag=True, help="Show detailed search results"
)
def ask(question, top_k, verbose):
    """Ask a question against indexed documents."""
    config = load_config()
    store_cfg = config["vector_store"]
    emb_cfg = config["embedder"]
    gen_cfg = config["generator"]

    store = ChromaStore(persist_dir=store_cfg["persist_dir"])

    if store.count() == 0:
        click.echo("请先索引文档后再提问。")
        return

    embedder = OllamaEmbedder(
        model=emb_cfg["model"],
        base_url=emb_cfg["base_url"],
    )
    query_vector = embedder.embed_query(question)
    results = store.search(query_vector, top_k=top_k)

    if not results:
        click.echo("未找到相关内容。")
        return

    from rag.models import SearchResult

    search_results = [
        SearchResult(chunk=r[0], score=r[1]) for r in results
    ]

    if verbose:
        for sr in search_results:
            src = sr.chunk.metadata.get("source", "?")
            page = sr.chunk.metadata.get("page", "?")
            click.echo(
                f"来源: {src}, 第{page}页 (相似度: {sr.score:.2f})"
            )
            click.echo(f"    {sr.chunk.text[:200]}...")
            click.echo()

    generator = OllamaGenerator(
        model=gen_cfg["model"],
        base_url=gen_cfg["base_url"],
        temperature=gen_cfg["temperature"],
    )

    try:
        response = generator.generate(question, search_results)
        click.echo(f"回答:\n{response.answer}")
    except Exception as e:
        click.echo(f"生成回答失败: {e}", err=True)


@cli.command()
def status():
    """Show indexed document status."""
    config = load_config()
    store = ChromaStore(
        persist_dir=config["vector_store"]["persist_dir"]
    )
    sources = store.list_sources()
    if not sources:
        click.echo("没有已索引的文档。")
        return
    click.echo(f"已索引文档 ({store.count()} 个片段):")
    for src in sources:
        click.echo(f"  - {src}")


@cli.command()
@click.argument("source")
def delete(source):
    """Delete a document from the index."""
    config = load_config()
    store = ChromaStore(
        persist_dir=config["vector_store"]["persist_dir"]
    )
    deleted = store.delete_by_source(source)
    click.echo(f"已删除 {deleted} 个片段 (来源: {source})")


@cli.command()
def health():
    """Check system health."""
    config = load_config()

    # Check Ollama
    ollama_ok = False
    models = []
    try:
        import ollama

        client = ollama.Client(host="http://localhost:11434")
        resp = client.list()
        models = [m["name"] for m in resp.get("models", [])]
        ollama_ok = True
    except Exception:
        pass

    # Check vector store
    store_ok = True
    try:
        store = ChromaStore(
            persist_dir=config["vector_store"]["persist_dir"]
        )
        store.count()
    except Exception:
        store_ok = False

    click.echo(
        f"Ollama:   {'OK' if ollama_ok else 'UNREACHABLE (请启动: ollama serve)'}"
    )
    click.echo(f"向量库:   {'OK' if store_ok else 'ERROR'}")
    if ollama_ok and models:
        click.echo(f"模型:     {', '.join(models)}")


if __name__ == "__main__":
    cli()
