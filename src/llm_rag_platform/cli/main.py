"""Command-line interface for the supported local RAG workflow."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel

from llm_rag_platform.rag.pipeline import RAGPipeline

console = Console()


@click.group()
@click.version_option(version="0.1.0")
def cli() -> None:
    """Local document ingestion and retrieval-augmented question answering."""


@cli.command()
@click.option(
    "--source",
    "-s",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="A supported file or directory.",
)
@click.option("--collection", "-c", default="default", show_default=True)
@click.option(
    "--database",
    type=click.Path(path_type=Path),
    default=Path("data/vectors.sqlite3"),
    show_default=True,
)
@click.option(
    "--embedding-model",
    default=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
    show_default=True,
)
def ingest(source: Path, collection: str, database: Path, embedding_model: str) -> None:
    """Chunk, embed, and persist local documents."""
    pipeline = RAGPipeline(
        embedding_model=embedding_model,
        database_path=database,
    )
    try:
        result = pipeline.ingest_path(source, collection=collection)
    finally:
        pipeline.close()

    console.print(
        Panel(
            f"Files found: {result['files_found']}\n"
            f"Chunks stored: {result['chunks_stored']}\n"
            f"Collection: {result['collection']}",
            title="Ingestion complete",
        )
    )
    for error in result["errors"]:
        console.print(f"[red]{error['source']}: {error['error']}[/red]")
    if result["errors"]:
        raise click.ClickException("Some files could not be ingested.")


@cli.command(name="query")
@click.option("--question", "-q", required=True, help="Question to ask.")
@click.option("--collection", "-c", default="default", show_default=True)
@click.option("--top-k", "-k", type=click.IntRange(min=1), default=5, show_default=True)
@click.option(
    "--database",
    type=click.Path(path_type=Path),
    default=Path("data/vectors.sqlite3"),
    show_default=True,
)
@click.option(
    "--embedding-model",
    default="intfloat/multilingual-e5-small",
    show_default=True,
)
def query(
    question: str,
    collection: str,
    top_k: int,
    database: Path,
    embedding_model: str,
) -> None:
    """Retrieve context and generate a grounded answer."""
    pipeline = RAGPipeline(
        embedding_model=embedding_model,
        database_path=database,
    )
    try:
        response = asyncio.run(
            pipeline.query(question, collection=collection, top_k=top_k)
        )
    finally:
        pipeline.close()

    console.print(Panel(response.answer, title="Answer"))
    if response.sources:
        console.print("\n[bold]Retrieved sources[/bold]")
        for index, source in enumerate(response.sources, start=1):
            metadata = source["metadata"]
            console.print(
                f"[{index}] {metadata.get('source', 'unknown')} "
                f"(score={source['score']:.3f}, id={source['id']})"
            )
    console.print(
        f"\n[dim]Retrieval: {response.retrieval_time:.2f}s | "
        f"Generation: {response.generation_time:.2f}s | "
        f"Total: {response.total_time:.2f}s[/dim]"
    )


if __name__ == "__main__":
    cli()
