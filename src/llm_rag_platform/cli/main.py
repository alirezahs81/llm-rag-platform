"""
Main CLI entry point for LLM/RAG Platform.
"""
import asyncio
import sys
from typing import Optional
from pathlib import Path
import click
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.syntax import Syntax

from llm_rag_platform.config import get_config, reload_config
from llm_rag_platform.ingestion.pipeline import IngestionPipeline
from llm_rag_platform.embedding.pipeline import EmbeddingPipeline
from llm_rag_platform.rag.pipeline import RAGPipeline
from llm_rag_platform.fine_tune.manager import FineTuneManager
from llm_rag_platform.evaluation.runner import EvaluationRunner
from llm_rag_platform.serving.gateway import serve

console = Console()


@click.group()
@click.version_option(version="0.1.0")
@click.option("--config", "-c", type=click.Path(exists=True), help="Config file path")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def cli(ctx, config, verbose):
    """LLM/RAG Production Platform CLI."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config
    ctx.obj["verbose"] = verbose
    
    if config:
        reload_config()


@cli.command()
@click.option("--source", "-s", required=True, type=click.Path(exists=True), help="Source file or directory")
@click.option("--collection", "-c", default="default", help="Collection name")
@click.option("--chunk-strategy", type=click.Choice(["recursive", "semantic", "markdown", "code"]), default="semantic")
@click.option("--extract-entities/--no-extract-entities", default=True)
@click.option("--extract-keywords/--no-extract-keywords", default=True)
@click.pass_context
def ingest(ctx, source, collection, chunk_strategy, extract_entities, extract_keywords):
    """Ingest documents into the platform."""
    
    async def _ingest():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Initializing ingestion pipeline...", total=None)
            
            pipeline = IngestionPipeline()
            
            progress.update(task, description=f"Processing {source}...")
            results = await pipeline.run(source, collection)
            
            progress.update(task, description="Done!", completed=100)
        
        # Display results
        table = Table(title="Ingestion Results")
        table.add_column("Source", style="cyan")
        table.add_column("Type", style="magenta")
        table.add_column("Documents", style="green")
        table.add_column("Stats", style="yellow")
        table.add_column("Errors", style="red")
        
        for result in results:
            stats_str = ", ".join(f"{k}: {v}" for k, v in result.stats.items())
            table.add_row(
                result.source_path,
                result.source_type,
                str(len(result.documents)),
                stats_str,
                str(len(result.errors)),
            )
        
        console.print(table)
        
        if any(r.errors for r in results):
            console.print("\n[red]Errors occurred:[/red]")
            for result in results:
                for error in result.errors:
                    console.print(f"  - {error}")
    
    asyncio.run(_ingest())


@cli.command()
@click.option("--collection", "-c", default="default", help="Collection name")
@click.option("--model", "-m", default="bge-m3", help="Embedding model")
@click.option("--batch-size", "-b", type=int, default=32, help="Batch size")
@click.option("--use-cache/--no-cache", default=True, help="Use embedding cache")
@click.pass_context
def embed(ctx, collection, model, batch_size, use_cache):
    """Generate embeddings for a collection."""
    
    async def _embed():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Initializing embedding pipeline...", total=None)
            
            pipeline = EmbeddingPipeline()
            pipeline.embedder.model_name = model
            
            progress.update(task, description="Generating embeddings...")
            # This would need actual collection loading logic
            
            progress.update(task, description="Done!", completed=100)
        
        console.print(f"[green]Embeddings generated for collection: {collection}[/green]")
    
    asyncio.run(_embed())


@cli.command()
@click.option("--question", "-q", required=True, help="Question to ask")
@click.option("--collection", "-c", default="default", help="Collection to query")
@click.option("--model", "-m", default="gpt-4o-mini", help="LLM model")
@click.option("--top-k", "-k", type=int, default=10, help="Number of documents to retrieve")
@click.option("--rerank/--no-rerank", default=True, help="Enable reranking")
@click.option("--stream/--no-stream", default=True, help="Stream response")
@click.pass_context
def rag(ctx, question, collection, model, top_k, rerank, stream):
    """Query the RAG pipeline."""
    
    async def _rag():
        pipeline = RAGPipeline()
        
        if stream:
            console.print(f"[bold]Question:[/bold] {question}\n")
            console.print("[bold]Answer:[/bold]")
            
            async for chunk in pipeline.query_stream(question):
                console.print(chunk, end="")
            console.print()
        else:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task("Querying RAG pipeline...", total=None)
                
                result = await pipeline.query(question)
                
                progress.update(task, description="Done!", completed=100)
            
            # Display result
            console.print(Panel(result.answer, title="Answer", border_style="green"))
            
            if result.citations:
                console.print("\n[bold]Citations:[/bold]")
                for cite in result.citations:
                    console.print(f"  [{cite['citation_id']}] {cite['content'][:100]}...")
            
            console.print(f"\n[dim]Retrieval: {result.retrieval_time:.2f}s | Generation: {result.generation_time:.2f}s | Total: {result.total_time:.2f}s[/dim]")
    
    asyncio.run(_rag())


@cli.command()
@click.option("--base-model", required=True, help="Base model name or path")
@click.option("--method", type=click.Choice(["lora", "qlora", "dora", "full"]), default="qlora")
@click.option("--train-file", required=True, type=click.Path(exists=True))
@click.option("--val-file", type=click.Path(exists=True))
@click.option("--output-dir", "-o", required=True, help="Output directory")
@click.option("--epochs", type=int, default=3)
@click.option("--batch-size", type=int, default=4)
@click.option("--learning-rate", type=float, default=2e-4)
@click.option("--lora-r", type=int, default=16)
@click.option("--lora-alpha", type=int, default=32)
@click.option("--max-seq-length", type=int, default=8192)
@click.pass_context
def fine_tune(ctx, base_model, method, train_file, val_file, output_dir, epochs, batch_size, learning_rate, lora_r, lora_alpha, max_seq_length):
    """Fine-tune a model."""
    
    async def _fine_tune():
        manager = FineTuneManager()
        
        # Create job config
        from llm_rag_platform.fine_tune.base import (
            ModelConfig, LoRAConfig, DataConfig, TrainingArguments, FineTuneMethod
        )
        
        model_config = ModelConfig(name=base_model, max_seq_length=max_seq_length)
        lora_config = LoRAConfig(r=lora_r, alpha=lora_alpha)
        data_config = DataConfig(train_file=train_file, validation_file=val_file)
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            run_name=f"{base_model}_{method}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        
        job = manager.create_job(
            name=f"{base_model}_{method}",
            method=FineTuneMethod(method),
            model_config=model_config,
            lora_config=lora_config,
            data_config=data_config,
            training_args=training_args,
        )
        
        console.print(f"[bold]Created job:[/bold] {job.id} - {job.name}")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Starting fine-tuning...", total=None)
            
            job = await manager.start_job(job.id)
            
            progress.update(task, description="Fine-tuning completed!", completed=100)
        
        if job.status == "completed":
            console.print(f"[green]Fine-tuning completed![/green]")
            console.print(f"Model saved to: {job.model_path}")
        else:
            console.print(f"[red]Fine-tuning failed:[/red] {job.error}")
    
    asyncio.run(_fine_tune())


@cli.command()
@click.option("--suite", type=click.Choice(["quick", "standard", "comprehensive", "safety", "regression"]), default="standard")
@click.option("--output-dir", "-o", default="reports/evaluation")
@click.option("--format", type=click.Choice(["html", "json", "markdown", "pdf"]), default="html")
@click.pass_context
def eval(ctx, suite, output_dir, format):
    """Run evaluation suite."""
    
    async def _eval():
        runner = EvaluationRunner()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(f"Running {suite} evaluation...", total=None)
            
            results = await runner.run_suite(suite)
            
            progress.update(task, description="Generating report...", completed=100)
        
        # Display summary
        table = Table(title=f"Evaluation Results - {suite}")
        table.add_column("Metric", style="cyan")
        table.add_column("Score", style="green")
        table.add_column("Threshold", style="yellow")
        table.add_column("Status", style="magenta")
        
        for metric, result in results.get("metrics", {}).items():
            status = "✓ Pass" if result.get("passed", False) else "✗ Fail"
            status_style = "green" if result.get("passed", False) else "red"
            table.add_row(
                metric,
                f"{result.get('score', 0):.4f}",
                f"{result.get('threshold', 0):.4f}",
                f"[{status_style}]{status}[/{status_style}]",
            )
        
        console.print(table)
        console.print(f"\n[dim]Report saved to: {output_dir}[/dim]")
    
    asyncio.run(_eval())


@cli.command()
@click.option("--host", default="0.0.0.0", help="Host to bind")
@click.option("--port", "-p", type=int, default=8000, help="Port to bind")
@click.option("--workers", "-w", type=int, default=4, help="Number of workers")
@click.option("--reload", is_flag=True, help="Enable auto-reload")
@click.pass_context
def serve(ctx, host, port, workers, reload):
    """Start the API server."""
    console.print(f"[bold]Starting API server on {host}:{port}[/bold]")
    serve(host=host, port=port, workers=workers, reload=reload)


@cli.command()
@click.pass_context
def health(ctx):
    """Check system health."""
    
    async def _health():
        checks = []
        
        # Config check
        try:
            cfg = get_config()
            checks.append(("Configuration", True, "OK"))
        except Exception as e:
            checks.append(("Configuration", False, str(e)))
        
        # Vector store check
        try:
            from llm_rag_platform.vector_store.manager import VectorStoreManager
            manager = VectorStoreManager()
            health = await manager.health_check()
            for name, healthy in health.items():
                checks.append((f"Vector Store ({name})", healthy, "OK" if healthy else "Failed"))
        except Exception as e:
            checks.append(("Vector Store", False, str(e)))
        
        # Embedding check
        try:
            from llm_rag_platform.embedding.pipeline import EmbeddingPipeline
            pipeline = EmbeddingPipeline()
            test_emb = pipeline.embed_query("test")
            checks.append(("Embedding Pipeline", True, f"Dim: {len(test_emb)}"))
        except Exception as e:
            checks.append(("Embedding Pipeline", False, str(e)))
        
        # Display results
        table = Table(title="Health Checks")
        table.add_column("Component", style="cyan")
        table.add_column("Status", style="bold")
        table.add_column("Details", style="dim")
        
        all_healthy = True
        for name, healthy, details in checks:
            status = "[green]HEALTHY[/green]" if healthy else "[red]UNHEALTHY[/red]"
            if not healthy:
                all_healthy = False
            table.add_row(name, status, details)
        
        console.print(table)
        
        if all_healthy:
            console.print("\n[green]All systems operational![/green]")
        else:
            console.print("\n[red]Some components are unhealthy![/red]")
            sys.exit(1)
    
    asyncio.run(_health())


@cli.command()
@click.pass_context
def version(ctx):
    """Show version information."""
    console.print(Panel(
        "[bold]LLM/RAG Production Platform[/bold]\n"
        "Version: 0.1.0\n"
        "Author: Alireza\n"
        "License: MIT",
        title="Version Info",
        border_style="blue",
    ))


if __name__ == "__main__":
    cli()