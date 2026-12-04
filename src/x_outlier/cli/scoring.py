"""Scoring & report generation CLI commands: score, report."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from x_outlier.cli.common import (
    console,
    err_console,
    open_db,
    resolve_region,
    score_and_save,
)
from x_outlier.config import (
    REPORT_FORMAT_EXTENSIONS,
    load_settings,
    resolve_artifact_path,
    validate_safe_dir,
)
from x_outlier.report import render_report_json, render_report_markdown
from x_outlier.scoring import compute_comparative_stats


def score(
    dataset: Annotated[str, typer.Argument(help="Dataset name to score locally ($0).")],
    region: Annotated[
        str | None, typer.Option("--region", "-r", help="Override regional profile.")
    ] = None,
    threshold: Annotated[
        float,
        typer.Option("--threshold", help="Minimum outlier_score to classify as 'outlier'."),
    ] = 2.2,
    top: Annotated[int, typer.Option("--top", help="Number of top posts to preview.")] = 10,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Compute normalized outlier scores and structural lifts locally ($0)."""
    with open_db(db) as database:
        ds = database.get_dataset(dataset)
        if ds is None:
            err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
            raise typer.Exit(code=1)

        region_code = region or ds.get("region")
        region_profile = resolve_region(region_code) if region_code else None

        scores = score_and_save(
            database,
            int(ds["id"]),
            region=region_profile,
            outlier_threshold=threshold,
        )
        if not scores:
            err_console.print(f"[yellow]Dataset '{dataset}' has no non-retweet posts.[/yellow]")
            raise typer.Exit(code=0)

        scored = database.get_scored_posts(int(ds["id"]))

    stats = compute_comparative_stats(scored)
    tiers = stats["tier_counts"]
    console.print(
        f"[bold]Dataset:[/bold] {dataset} | [bold]Posts:[/bold] {stats['total_posts']} | "
        f"[green]Outliers: {tiers['outlier']}[/green] · "
        f"Above avg: {tiers['above_avg']} · Baseline: {tiers['baseline']} · "
        f"Below avg: {tiers['below_avg']}"
    )

    top_table = Table(title=f"Top {min(top, len(scored))} Scored Posts")
    top_table.add_column("Score", justify="right", style="bold green")
    top_table.add_column("Tier", no_wrap=True)
    top_table.add_column("Type", style="cyan", no_wrap=True)
    top_table.add_column("Author")
    top_table.add_column("Followers", justify="right")
    top_table.add_column("Likes", justify="right")
    top_table.add_column("Bkmks", justify="right")
    top_table.add_column("Hook (preview)")

    for item in scored[:top]:
        hook = item.post.text.strip().splitlines()[0] if item.post.text.strip() else ""
        if len(hook) > 65:
            hook = hook[:62] + "..."
        top_table.add_row(
            f"{item.score.outlier_score:.2f}x",
            item.score.tier,
            item.score.archetype,
            f"@{item.author.username}",
            f"{item.author.followers_count:,}",
            str(item.post.like_count),
            str(item.post.bookmark_count),
            hook,
        )
    console.print(top_table)

    lift_table = Table(title="Strongest Structural Lifts (Outliers vs Baseline)")
    lift_table.add_column("Trait")
    lift_table.add_column("Src", style="magenta", justify="center")
    lift_table.add_column("Outliers", justify="right")
    lift_table.add_column("Baseline", justify="right")
    lift_table.add_column("Delta", justify="right")
    lift_table.add_column("Fisher p", justify="right")
    lift_table.add_column("FDR q", justify="right")
    lift_table.add_column("Conf.", justify="center")

    for trait in stats["trait_lifts"][:8]:
        delta = trait["delta_pp"]
        color = "green" if delta > 0 else ("red" if delta < 0 else "white")
        sign = "+" if delta > 0 else ""
        lift_table.add_row(
            trait["label"],
            str(trait.get("source", "structural")),
            f"{trait['outlier_pct']}%",
            f"{trait['baseline_pct']}%",
            f"[{color}]{sign}{delta} pp[/{color}]",
            f"{trait['p_value']:.4f}",
            f"{trait['q_value']:.4f}",
            str(trait["confidence"]),
        )
    console.print(lift_table)

    cov = stats.get("annotation_coverage") or {}
    if cov.get("llm_annotated_posts", 0) > 0:
        console.print(
            f"[dim]Semantic annotations (LLM): {cov['llm_annotated_posts']}/"
            f"{cov['total_posts']} posts ({cov['coverage_pct']}%)[/dim]"
        )


def report(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: markdown or json."),
    ] = "markdown",
    top: Annotated[int, typer.Option("--top", help="Number of top outliers to include.")] = 15,
    baseline: Annotated[
        int,
        typer.Option("--baseline", help="Number of baseline contrast posts to include."),
    ] = 8,
    max_per_author: Annotated[
        int,
        typer.Option(
            "--max-per-author",
            help="Soft cap on posts per author in top/baseline samples to preserve diversity.",
        ),
    ] = 3,
    anonymize: Annotated[
        bool,
        typer.Option("--anonymize/--no-anonymize", help="Anonymize handles in exported report."),
    ] = True,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Write report to a custom file/directory, or '-' for stdout.",
        ),
    ] = None,
    stdout: Annotated[
        bool,
        typer.Option(
            "--stdout",
            help="Print report to stdout instead of writing to reports/<dataset>.<ext>.",
        ),
    ] = False,
    reports_dir: Annotated[
        Path | None,
        typer.Option("--reports-dir", help="Override default reports/ directory."),
    ] = None,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Export a sanitized, prompt-injection-hardened analysis report into reports/ by default."""
    fmt_norm = fmt.strip().lower()
    if fmt_norm not in REPORT_FORMAT_EXTENSIONS:
        err_console.print("[red]Error:[/red] --format must be 'markdown' or 'json'.")
        raise typer.Exit(code=2)

    out_is_dash = out is not None and str(out) == "-"
    if stdout and out is not None and not out_is_dash:
        err_console.print("[red]Error:[/red] --stdout and --out cannot be used together.")
        raise typer.Exit(code=2)

    write_to_stdout = stdout or out_is_dash
    settings = load_settings(db_path_override=db, reports_dir_override=reports_dir)
    ext = REPORT_FORMAT_EXTENSIONS[fmt_norm]

    target_path: Path | None = None
    if not write_to_stdout:
        try:
            if out is not None:
                out_path = out.expanduser()
                if out_path.is_symlink():
                    raise ValueError(f"{out_path} is a symlink.")
                if out_path.exists() and out_path.is_dir():
                    target_path = resolve_artifact_path(out_path, dataset, ext, create_dir=False)
                else:
                    validate_safe_dir(out_path.parent, create=False)
                    target_path = out_path
            else:
                target_path = settings.report_path(dataset, fmt_norm, create_dir=False)
        except ValueError as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    with open_db(db) as database:
        ds = database.get_dataset(dataset)
        if ds is None:
            err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
            raise typer.Exit(code=1)

        scored = database.get_scored_posts(int(ds["id"]))
        if not scored:
            region_profile = resolve_region(ds["region"]) if ds.get("region") else None
            scores = score_and_save(database, int(ds["id"]), region=region_profile)
            if not scores:
                err_console.print(f"[yellow]Dataset '{dataset}' has no posts.[/yellow]")
                raise typer.Exit(code=1)
            scored = database.get_scored_posts(int(ds["id"]))

    if fmt_norm == "json":
        rendered = render_report_json(
            dataset=ds,
            scored=scored,
            top_n=top,
            baseline_n=baseline,
            anonymize=anonymize,
            max_per_author=max_per_author,
        )
    else:
        rendered = render_report_markdown(
            dataset=ds,
            scored=scored,
            top_n=top,
            baseline_n=baseline,
            anonymize=anonymize,
            max_per_author=max_per_author,
        )

    if write_to_stdout or target_path is None:
        typer.echo(rendered)
        return

    try:
        validate_safe_dir(target_path.parent, create=True)
        if target_path.is_symlink():
            raise ValueError(f"{target_path} is a symlink.")
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    target_path.write_text(rendered, encoding="utf-8")
    console.print(f"[green]Report written to:[/green] {target_path}")
