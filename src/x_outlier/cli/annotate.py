"""Semantic annotation & standalone LLM enrichment CLI commands."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.panel import Panel

from x_outlier.cli.common import (
    console,
    err_console,
    load_or_init_scored_dataset,
    open_db,
    resolve_region,
    score_and_save,
)
from x_outlier.config import LlmConfig, load_settings, validate_safe_dir
from x_outlier.semantic import (
    ANNOTATION_SCHEMA_VERSION,
    LlmAnnotatorClient,
    LlmApiError,
    estimate_enrichment,
    parse_annotation_payload,
    post_text_hash,
    render_annotation_export,
    select_posts_for_annotation,
)

annotate_app = typer.Typer(
    name="annotate",
    help="Agent-in-the-loop semantic annotation (export -> classify -> import).",
    no_args_is_help=True,
)


@annotate_app.command("status")
def annotate_status(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Show cached LLM semantic annotation coverage for a dataset."""
    with open_db(db) as database:
        ds = database.get_dataset(dataset)
        if ds is None:
            err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
            raise typer.Exit(code=1)
        summary = database.get_dataset_annotation_summary(
            int(ds["id"]), schema_version=ANNOTATION_SCHEMA_VERSION
        )

    if as_json:
        typer.echo(json.dumps({"dataset": dataset, **summary}, indent=2, ensure_ascii=False))
        return

    src_lines = (
        "\n".join(
            f"  - {s['provider']} / {s['model']}: {s['count']} posts" for s in summary["sources"]
        )
        or "  (none yet)"
    )
    console.print(
        Panel.fit(
            f"[bold]Dataset:[/bold] {dataset}\n"
            f"[bold]Annotated:[/bold] {summary['annotated_posts']}/{summary['total_posts']} "
            f"({summary['coverage_pct']}%)\n"
            f"[bold]Unannotated:[/bold] {summary['unannotated_posts']}\n"
            f"[bold]Sources:[/bold]\n{src_lines}",
            title="Semantic Annotation Coverage",
        )
    )


@annotate_app.command("export")
def annotate_export(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    limit: Annotated[
        int,
        typer.Option("--limit", help="Max posts to export (balanced outliers + baseline)."),
    ] = 40,
    include_all: Annotated[
        bool,
        typer.Option("--all", help="Export all unannotated posts instead of a balanced subset."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Include posts that already have cached annotations."),
    ] = False,
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Export format: markdown or json."),
    ] = "markdown",
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Write export to a file instead of stdout."),
    ] = None,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Export sanitized candidate posts + strict schema for agent-in-the-loop classification."""
    fmt_norm = fmt.strip().lower()
    if fmt_norm not in ("markdown", "json"):
        err_console.print("[red]Error:[/red] --format must be 'markdown' or 'json'.")
        raise typer.Exit(code=2)

    with open_db(db) as database:
        _, scored = load_or_init_scored_dataset(database, dataset)
        cached = database.get_annotations_for_posts(
            [s.post.id for s in scored],
            schema_version=ANNOTATION_SCHEMA_VERSION,
        )
        existing_hashes = {pid: rec.text_hash for pid, rec in cached.items()}

    candidates = select_posts_for_annotation(
        scored,
        existing_hashes=existing_hashes,
        limit=0 if include_all else limit,
        include_all=include_all,
        force=force,
    )

    if not candidates:
        if fmt_norm == "json":
            typer.echo(
                json.dumps(
                    {
                        "dataset": dataset,
                        "schema_version": ANNOTATION_SCHEMA_VERSION,
                        "posts": [],
                    },
                    indent=2,
                )
            )
        else:
            console.print(
                f"[green]All selected posts in '{dataset}' already have cached "
                "annotations.[/green] Pass --force to re-export."
            )
        return

    rendered = render_annotation_export(dataset_name=dataset, items=candidates, fmt=fmt_norm)
    if out is not None:
        out_path = out.expanduser()
        try:
            if out_path.is_symlink():
                raise ValueError(f"{out_path} is a symlink.")
            validate_safe_dir(out_path.parent, create=True)
        except ValueError as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        out_path.write_text(rendered, encoding="utf-8")
        console.print(f"[green]Exported {len(candidates)} posts to:[/green] {out_path}")
        return

    typer.echo(rendered)


@annotate_app.command("import")
def annotate_import(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", help="Path to JSON annotations file (defaults to stdin)."),
    ] = None,
    provider: Annotated[
        str, typer.Option("--provider", help="Provider label stored in cache.")
    ] = "agent",
    model: Annotated[
        str, typer.Option("--model", help="Model label stored in cache.")
    ] = "external",
    auto_score: Annotated[
        bool,
        typer.Option("--auto-score/--no-auto-score", help="Re-score dataset after importing."),
    ] = True,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Validate and cache semantic JSON annotations into SQLite, then re-score locally ($0)."""
    if file is not None:
        src = file.expanduser()
        if not src.exists() or not src.is_file():
            err_console.print(f"[red]Error:[/red] File not found: {src}")
            raise typer.Exit(code=1)
        raw_text = src.read_text(encoding="utf-8")
    else:
        if sys.stdin.isatty():
            err_console.print(
                "[red]Error:[/red] Pipe JSON annotations via stdin or pass "
                "[cyan]--file <path>[/cyan]."
            )
            raise typer.Exit(code=2)
        raw_text = sys.stdin.read()

    if not raw_text.strip():
        err_console.print("[red]Error:[/red] Annotation input cannot be empty.")
        raise typer.Exit(code=2)

    with open_db(db) as database:
        ds = database.get_dataset(dataset)
        if ds is None:
            err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
            raise typer.Exit(code=1)

        dataset_id = int(ds["id"])
        items = database.get_dataset_posts(dataset_id)
        valid_ids = {it.post.id for it in items}
        text_hashes = {it.post.id: post_text_hash(it.post.text) for it in items}

        try:
            records, skipped = parse_annotation_payload(
                raw_text,
                valid_post_ids=valid_ids,
                text_hashes=text_hashes,
                provider=provider,
                model=model,
            )
        except (ValueError, json.JSONDecodeError) as exc:
            err_console.print(f"[red]Error:[/red] Invalid annotation JSON: {exc}")
            raise typer.Exit(code=2) from exc

        if not records:
            err_console.print(
                f"[red]Error:[/red] No valid annotations matched posts in '{dataset}' "
                f"(skipped: {skipped})."
            )
            raise typer.Exit(code=1)

        saved = database.upsert_annotations(records)
        console.print(
            f"[green]Cached {saved} semantic annotations[/green] for [bold]{dataset}[/bold]"
            + (f" [yellow](skipped {skipped} invalid/unknown)[/yellow]" if skipped else "")
        )

        if auto_score:
            region_profile = resolve_region(ds["region"]) if ds.get("region") else None
            scores = score_and_save(database, dataset_id, region=region_profile)
            outlier_cnt = sum(1 for s in scores if s.tier == "outlier")
            console.print(
                f"Re-scored {len(scores)} posts locally ($0) → "
                f"[bold green]{outlier_cnt} outliers[/bold green]."
            )


def enrich(
    dataset: Annotated[str, typer.Argument(help="Dataset name to semantically enrich.")],
    limit: Annotated[
        int,
        typer.Option("--limit", help="Max posts to enrich (balanced outliers + baseline)."),
    ] = 40,
    include_all: Annotated[
        bool,
        typer.Option("--all", help="Enrich all unannotated posts in the dataset."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-annotate posts that already have cached annotations."),
    ] = False,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="Posts per LLM request."),
    ] = 12,
    base_url: Annotated[
        str | None,
        typer.Option(
            "--base-url",
            help="OpenAI-compatible API base URL (e.g. http://localhost:11434/v1 for Ollama).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model name (e.g. qwen2.5:7b, gpt-4o-mini)."),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", help="API key override (not needed for local Ollama)."),
    ] = None,
    max_cost: Annotated[
        float,
        typer.Option("--max-cost", help="Hard USD budget cap for remote LLM calls."),
    ] = 0.25,
    auto_score: Annotated[
        bool,
        typer.Option("--auto-score/--no-auto-score", help="Re-score dataset after enriching."),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Show enrichment plan & estimated cost without calling LLM.",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip interactive confirmation prompt."),
    ] = False,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Enrich a dataset with LLM semantic annotations directly via OpenAI-compatible or Ollama."""
    settings = load_settings(db_path_override=db)
    llm_cfg = LlmConfig(
        base_url=(base_url or settings.llm.base_url).rstrip("/"),
        api_key=api_key if api_key is not None else settings.llm.api_key,
        model=model or settings.llm.model,
        input_cost_per_1m=settings.llm.input_cost_per_1m,
        output_cost_per_1m=settings.llm.output_cost_per_1m,
    )

    with open_db(db) as database:
        ds, scored = load_or_init_scored_dataset(database, dataset)
        dataset_id = int(ds["id"])
        cached = database.get_annotations_for_posts(
            [s.post.id for s in scored],
            schema_version=ANNOTATION_SCHEMA_VERSION,
        )
        existing_hashes = {pid: rec.text_hash for pid, rec in cached.items()}

        candidates = select_posts_for_annotation(
            scored,
            existing_hashes=existing_hashes,
            limit=0 if include_all else limit,
            include_all=include_all,
            force=force,
        )

        if not candidates:
            console.print(
                f"[green]All selected posts in '{dataset}' already have cached semantic "
                "annotations.[/green] Zero LLM calls needed."
            )
            return

        est = estimate_enrichment(candidates, llm_config=llm_cfg, batch_size=batch_size)
        cost_label = (
            "[green]$0.000 (local endpoint)[/green]"
            if est.is_local
            else f"[yellow]~${est.estimated_cost_usd:.4f}[/yellow] (cap: ${max_cost:.2f})"
        )
        console.print(
            Panel.fit(
                f"Dataset: [bold]{dataset}[/bold]\n"
                f"Endpoint: [cyan]{llm_cfg.base_url}[/cyan] | Model: [bold]{llm_cfg.model}[/bold]\n"
                f"Posts to annotate: {est.candidate_posts} "
                f"({est.batches} batches of ≤{batch_size})\n"
                f"Est. tokens: ~{est.estimated_input_tokens:,} in / "
                f"~{est.estimated_output_tokens:,} out\n"
                f"Est. cost: {cost_label}",
                title="Semantic Enrichment Plan",
            )
        )

        if dry_run:
            console.print("[yellow]Dry run complete — zero LLM calls made.[/yellow]")
            return

        if not est.is_local and not yes:
            confirmed = typer.confirm("Proceed with remote LLM enrichment?", default=False)
            if not confirmed:
                console.print("Aborted — zero LLM calls made.")
                raise typer.Exit(code=0)

        try:
            with LlmAnnotatorClient(llm_cfg) as client:
                res = client.annotate_posts(
                    candidates,
                    batch_size=batch_size,
                    max_cost_usd=max_cost,
                )
        except (ValueError, LlmApiError, httpx.HTTPError) as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        saved = database.upsert_annotations(res.records)
        console.print(
            f"[green]Annotated {saved} posts[/green] across {res.batches_completed} batch(es) "
            f"({res.input_tokens:,} in / {res.output_tokens:,} out tokens · "
            f"est. [bold]${res.estimated_cost_usd:.4f}[/bold])"
            + (" [yellow](stopped at budget cap)[/yellow]" if res.budget_capped else "")
            + (f" [yellow](skipped {res.skipped_items})[/yellow]" if res.skipped_items else "")
        )

        if auto_score and saved > 0:
            region_profile = resolve_region(ds["region"]) if ds.get("region") else None
            scores = score_and_save(database, dataset_id, region=region_profile)
            outlier_cnt = sum(1 for s in scores if s.tier == "outlier")
            console.print(
                f"Re-scored {len(scores)} posts locally ($0) → "
                f"[bold green]{outlier_cnt} outliers[/bold green]."
            )
