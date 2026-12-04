"""Workspace management CLI commands: init, regions, demo, datasets, usage, wipe."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.panel import Panel
from rich.table import Table

from x_outlier.cli.common import (
    console,
    err_console,
    format_bytes,
    open_db,
    resolve_region,
    score_and_save,
)
from x_outlier.config import load_settings, validate_safe_dir
from x_outlier.db import OutlierDB, validate_outlier_db
from x_outlier.demo import build_demo_data
from x_outlier.regions import load_regions
from x_outlier.scoring import compute_comparative_stats
from x_outlier.x_client import XApiClient, XApiError


def init(
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Initialize local data/, reports/, playbooks/, SQLite database, and .env template."""
    settings = load_settings(db_path_override=db)
    workspace_dirs = (settings.data_dir, settings.reports_dir, settings.playbooks_dir)

    try:
        for directory in workspace_dirs:
            validate_safe_dir(directory, create=False)
        for directory in workspace_dirs:
            validate_safe_dir(directory, create=True)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    with OutlierDB(settings.db_path) as database:
        database.init_schema()

    cwd_env = settings.workspace_dir / ".env"
    home_env = settings.home_dir / ".env"
    example_path = settings.home_dir / ".env.example"
    created_env = False
    if not cwd_env.exists() and not home_env.exists() and example_path.exists():
        shutil.copyfile(example_path, cwd_env)
        created_env = True

    console.print(f"[green]Initialized workspace directories:[/green] {settings.workspace_dir}")
    console.print(f"  data:      {settings.data_dir} (db: {settings.db_path.name})")
    console.print(f"  reports:   {settings.reports_dir}")
    console.print(f"  playbooks: {settings.playbooks_dir}")
    if created_env:
        console.print(
            f"[green]Created {cwd_env}[/green] from .env.example (add X_BEARER_TOKEN when ready)."
        )
    elif cwd_env.exists():
        token_status = "configured" if settings.bearer_token else "empty"
        console.print(f"{cwd_env} already exists (X_BEARER_TOKEN: {token_status}).")
    elif home_env.exists():
        token_status = "configured" if settings.bearer_token else "empty"
        console.print(
            f"Using read-only fallback config from {home_env} (X_BEARER_TOKEN: {token_status})."
        )

    console.print("\nNext steps:")
    console.print("  1. Test everything locally at $0:  [cyan]x-outlier demo[/cyan]")
    console.print("  2. Generate the report:            [cyan]x-outlier report demo-tech-es[/cyan]")
    console.print(
        "  3. Add X_BEARER_TOKEN to .env and run [cyan]x-outlier estimate --query '...'[/cyan]"
    )


def regions() -> None:
    """List available regional profiles (built-in + optional regions.toml)."""
    all_regions = load_regions()
    table = Table(title="Regional Profiles")
    table.add_column("Code", style="cyan", no_wrap=True)
    table.add_column("Name")
    table.add_column("Lang", style="magenta")
    table.add_column("Location Keywords (sample)")
    table.add_column("Curated Accounts")

    for code in sorted(all_regions):
        r = all_regions[code]
        kw_sample = ", ".join(r.location_keywords[:5])
        if len(r.location_keywords) > 5:
            kw_sample += f" (+{len(r.location_keywords) - 5} more)"
        curated = ", ".join(f"@{a}" for a in r.curated_accounts[:4]) or "-"
        table.add_row(r.code, r.name, r.lang or "-", kw_sample or "-", curated)

    console.print(table)


def demo(
    name: Annotated[str | None, typer.Option("--name", help="Dataset name.")] = None,
    lang: Annotated[str, typer.Option("--lang", help="Demo language: es or en.")] = "es",
    region: Annotated[str | None, typer.Option("--region", help="Region tag override.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Seed a realistic synthetic dataset locally ($0) and run scoring immediately."""
    lang_norm = lang.strip().lower()
    if lang_norm not in ("es", "en"):
        err_console.print("[red]Error:[/red] --lang must be 'es' or 'en'.")
        raise typer.Exit(code=2)

    dataset_name = name or f"demo-tech-{lang_norm}"
    region_code = region or ("latam" if lang_norm == "es" else "us")
    region_profile = resolve_region(region_code)

    users, posts = build_demo_data(lang=lang_norm)

    with open_db(db) as database:
        dataset_id = database.get_or_create_dataset(
            dataset_name,
            description=f"Synthetic {lang_norm.upper()} demo dataset (zero API cost)",
            source_type="demo",
            region=region_profile.code if region_profile else None,
        )
        database.upsert_users(users)
        total, inserted = database.upsert_posts(dataset_id, posts)
        score_and_save(database, dataset_id, region=region_profile)
        scored = database.get_scored_posts(dataset_id)

    stats = compute_comparative_stats(scored)
    tiers = stats["tier_counts"]
    console.print(
        Panel.fit(
            f"[green]Demo dataset ready:[/green] [bold]{dataset_name}[/bold]\n"
            f"Accounts: {len(users)} | Posts loaded: {total} (new: {inserted})\n"
            f"Tiers: [bold green]{tiers['outlier']} outliers[/bold green], "
            f"{tiers['above_avg']} above_avg, {tiers['baseline']} baseline, "
            f"{tiers['below_avg']} below_avg\n"
            f"API Cost: [bold]$0.00[/bold]\n\n"
            f"Run [cyan]x-outlier score {dataset_name}[/cyan] or "
            f"[cyan]x-outlier report {dataset_name}[/cyan]",
            title="x-outlier Demo",
        )
    )


def datasets(
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
) -> None:
    """List locally cached datasets."""
    with open_db(db) as database:
        rows = database.list_datasets()

    if as_json:
        typer.echo(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    if not rows:
        console.print(
            "No datasets found. Run [cyan]x-outlier demo[/cyan] or [cyan]x-outlier fetch[/cyan]."
        )
        return

    table = Table(title="Local Datasets")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Source")
    table.add_column("Region")
    table.add_column("Posts", justify="right")
    table.add_column("Outliers", justify="right", style="green")
    table.add_column("Updated (UTC)")

    for r in rows:
        table.add_row(
            str(r["name"]),
            str(r["source_type"]),
            str(r["region"] or "-"),
            str(r["post_count"]),
            str(r["outlier_count"] or 0),
            str(r["updated_at"]),
        )
    console.print(table)


def usage(
    live: Annotated[
        bool,
        typer.Option("--live", help="Also query official GET /2/usage/tweets."),
    ] = False,
    days: Annotated[int, typer.Option("--days", help="Lookback days for --live usage.")] = 7,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Show local X API audit log & cumulative estimated spend."""
    settings = load_settings(db_path_override=db)
    with open_db(db) as database:
        summary = database.get_usage_summary()

    totals = summary["totals"]
    console.print(
        Panel.fit(
            f"Runs recorded: {totals.get('total_runs', 0)}\n"
            f"Posts fetched: {totals.get('total_posts_fetched', 0):,}\n"
            f"Users fetched: {totals.get('total_users_fetched', 0):,}\n"
            f"Count requests: {totals.get('total_counts_requests', 0):,}\n"
            f"Cumulative est. spend: "
            f"[bold yellow]${totals.get('total_estimated_cost_usd', 0.0):.3f}[/bold yellow]",
            title="Local X API Usage Log",
        )
    )

    recent = summary["recent_runs"]
    if recent:
        table = Table(title="Recent Fetch Runs")
        table.add_column("Date (UTC)")
        table.add_column("Dataset")
        table.add_column("Endpoint")
        table.add_column("Posts", justify="right")
        table.add_column("Users", justify="right")
        table.add_column("Est. USD", justify="right")
        table.add_column("Status")

        for r in recent:
            table.add_row(
                str(r["created_at"]),
                str(r["dataset_name"] or "-"),
                str(r["endpoint"]),
                str(r["posts_fetched"]),
                str(r["users_fetched"]),
                f"${r['estimated_cost_usd']:.3f}",
                str(r["status"]),
            )
        console.print(table)

    if live:
        if not settings.bearer_token:
            err_console.print("[red]Error:[/red] --live requires X_BEARER_TOKEN in .env.")
            raise typer.Exit(code=1)
        try:
            with XApiClient(settings.bearer_token, pricing=settings.pricing) as client:
                live_data = client.get_usage(days=days)
        except XApiError as exc:
            err_console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc
        console.print(
            Panel(json.dumps(live_data, indent=2), title=f"Official X API Usage ({days}d)")
        )


def wipe(
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip interactive confirmation prompt."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview directories and files that would be deleted without removing anything.",
        ),
    ] = False,
) -> None:
    """Wipe local data/, reports/, and playbooks/ directories in the current working directory.

    Operates strictly on the current working directory (never on the installed repo unless
    cwd is the repo itself) and verifies that data/x-outlier.db carries x-outlier's SQLite
    application_id before touching anything.
    """
    settings = load_settings()
    workspace = settings.workspace_dir

    if settings.db_path.is_relative_to(settings.data_dir):
        db_to_validate = settings.db_path
    else:
        db_to_validate = settings.data_dir / "x-outlier.db"

    valid_db, reason = validate_outlier_db(db_to_validate)
    if not valid_db:
        err_console.print(f"[red]Refusing to wipe {workspace}:[/red] {reason}")
        err_console.print(
            "Run [cyan]x-outlier wipe[/cyan] from an x-outlier workspace containing a valid "
            "SQLite database stamped by x-outlier."
        )
        raise typer.Exit(code=1)

    candidates = [settings.data_dir, settings.reports_dir, settings.playbooks_dir]
    target_dirs: list[Path] = []
    for directory in candidates:
        try:
            resolved = validate_safe_dir(directory, create=False)
        except ValueError as exc:
            err_console.print(f"[red]Refusing to wipe {workspace}:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        if not resolved.is_relative_to(workspace):
            err_console.print(
                f"[red]Refusing to wipe {workspace}:[/red] {directory} escapes workspace."
            )
            raise typer.Exit(code=1)
        if directory.exists():
            target_dirs.append(directory)

    table = Table(title=f"x-outlier Wipe Preview ({workspace})")
    table.add_column("Directory", style="cyan")
    table.add_column("Files", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Contents (sample)")

    total_files = 0
    total_bytes = 0
    for directory in target_dirs:
        files = sorted(p for p in directory.rglob("*") if p.is_file() or p.is_symlink())
        dir_bytes = sum(p.lstat().st_size for p in files)
        total_files += len(files)
        total_bytes += dir_bytes

        sample_names = [str(p.relative_to(directory)) for p in files[:5]]
        if len(files) > 5:
            sample_names.append(f"(+{len(files) - 5} more)")
        table.add_row(
            str(directory),
            str(len(files)),
            format_bytes(dir_bytes),
            ", ".join(sample_names) or "(empty directory)",
        )

    console.print(table)
    console.print(
        f"Total to remove: [bold red]{len(target_dirs)} directories[/bold red], "
        f"[bold]{total_files} files[/bold] ({format_bytes(total_bytes)})."
    )
    console.print("[dim]Preserved: .env, regions.toml, and all other workspace files.[/dim]")

    if dry_run:
        console.print("[yellow]Dry run complete — nothing was deleted.[/yellow]")
        return

    if not yes:
        try:
            confirmed = typer.confirm(
                f"Permanently delete these {len(target_dirs)} directories in {workspace}?",
                default=False,
            )
        except typer.Abort:
            err_console.print(
                "[yellow]Aborted — nothing was deleted.[/yellow] "
                "Pass [cyan]--yes[/cyan] to confirm non-interactively."
            )
            raise typer.Exit(code=1) from None
        if not confirmed:
            console.print("Aborted — nothing was deleted.")
            raise typer.Exit(code=0)

    for directory in target_dirs:
        shutil.rmtree(directory)

    console.print(
        f"[green]Wiped {len(target_dirs)} directories[/green] "
        f"({total_files} files, {format_bytes(total_bytes)}) from {workspace}."
    )
