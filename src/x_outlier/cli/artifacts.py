"""Local artifact inspection & management subcommands: reports/, playbooks/."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from x_outlier.cli.common import (
    console,
    ctx_dir_override,
    err_console,
    format_bytes,
    format_mtime_utc,
)
from x_outlier.config import (
    REPORT_FORMAT_EXTENSIONS,
    list_safe_artifacts,
    load_settings,
)

reports_app = typer.Typer(
    name="reports",
    help="List, inspect, and locate reports in reports/.",
    invoke_without_command=True,
)
playbooks_app = typer.Typer(
    name="playbooks",
    help="List, inspect, locate, and save playbooks in playbooks/.",
    invoke_without_command=True,
)


def _render_reports_list(*, reports_dir: Path | None, as_json: bool) -> None:
    settings = load_settings(reports_dir_override=reports_dir)
    try:
        files = list_safe_artifacts(settings.reports_dir, ("md", "json"))
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    rows = [
        {
            "name": p.stem,
            "format": "json" if p.suffix.lower() == ".json" else "markdown",
            "filename": p.name,
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "updated_at": format_mtime_utc(p),
        }
        for p in files
    ]

    if as_json:
        typer.echo(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    if not rows:
        console.print(
            f"No reports found in {settings.reports_dir}. "
            "Run [cyan]x-outlier report <dataset>[/cyan]."
        )
        return

    table = Table(title=f"Local Reports ({settings.reports_dir})")
    table.add_column("Dataset", style="cyan", no_wrap=True)
    table.add_column("Format", style="magenta")
    table.add_column("File")
    table.add_column("Size", justify="right")
    table.add_column("Updated (UTC)")

    for r in rows:
        table.add_row(
            str(r["name"]),
            str(r["format"]),
            str(r["filename"]),
            format_bytes(int(r["size_bytes"])),
            str(r["updated_at"]),
        )
    console.print(table)


@reports_app.callback(invoke_without_command=True)
def reports_callback(
    ctx: typer.Context,
    reports_dir: Annotated[
        Path | None,
        typer.Option("--reports-dir", help="Override default reports/ directory."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
) -> None:
    """List, inspect, and locate reports in reports/ (defaults to list)."""
    ctx.obj = {"reports_dir": reports_dir}
    if ctx.invoked_subcommand is None:
        _render_reports_list(reports_dir=reports_dir, as_json=as_json)


@reports_app.command("list")
def reports_list(
    ctx: typer.Context,
    reports_dir: Annotated[
        Path | None,
        typer.Option("--reports-dir", help="Override default reports/ directory."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
) -> None:
    """List locally generated reports in reports/."""
    effective_dir = ctx_dir_override(ctx, "reports_dir", reports_dir)
    _render_reports_list(reports_dir=effective_dir, as_json=as_json)


@reports_app.command("path")
def reports_path(
    ctx: typer.Context,
    dataset: Annotated[str, typer.Argument(help="Dataset/report name.")],
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Report format: markdown or json."),
    ] = "markdown",
    reports_dir: Annotated[
        Path | None,
        typer.Option("--reports-dir", help="Override default reports/ directory."),
    ] = None,
) -> None:
    """Print the safe default path for a report in reports/."""
    fmt_norm = fmt.strip().lower()
    if fmt_norm not in REPORT_FORMAT_EXTENSIONS:
        err_console.print("[red]Error:[/red] --format must be 'markdown' or 'json'.")
        raise typer.Exit(code=2)

    effective_dir = ctx_dir_override(ctx, "reports_dir", reports_dir)
    settings = load_settings(reports_dir_override=effective_dir)
    try:
        target = settings.report_path(dataset, fmt_norm, create_dir=False)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    typer.echo(str(target))


@reports_app.command("show")
def reports_show(
    ctx: typer.Context,
    dataset: Annotated[str, typer.Argument(help="Dataset/report name.")],
    fmt: Annotated[
        str | None,
        typer.Option("--format", "-f", help="Report format: markdown or json."),
    ] = None,
    reports_dir: Annotated[
        Path | None,
        typer.Option("--reports-dir", help="Override default reports/ directory."),
    ] = None,
) -> None:
    """Print a generated report from reports/."""
    effective_dir = ctx_dir_override(ctx, "reports_dir", reports_dir)
    settings = load_settings(reports_dir_override=effective_dir)

    if fmt is not None:
        fmt_norm = fmt.strip().lower()
        if fmt_norm not in REPORT_FORMAT_EXTENSIONS:
            err_console.print("[red]Error:[/red] --format must be 'markdown' or 'json'.")
            raise typer.Exit(code=2)
        formats_to_try = [fmt_norm]
    else:
        formats_to_try = ["markdown", "json"]

    target: Path | None = None
    first_candidate: Path | None = None
    try:
        for candidate_fmt in formats_to_try:
            candidate = settings.report_path(dataset, candidate_fmt, create_dir=False)
            if first_candidate is None:
                first_candidate = candidate
            if candidate.exists():
                target = candidate
                break
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if target is None:
        err_console.print(
            f"[red]Error:[/red] Report not found: {first_candidate}. "
            f"Run [cyan]x-outlier report {dataset}[/cyan] first."
        )
        raise typer.Exit(code=1)

    typer.echo(target.read_text(encoding="utf-8"), nl=False)


def _render_playbooks_list(*, playbooks_dir: Path | None, as_json: bool) -> None:
    settings = load_settings(playbooks_dir_override=playbooks_dir)
    try:
        files = list_safe_artifacts(settings.playbooks_dir, ("md",))
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    rows = [
        {
            "name": p.stem,
            "filename": p.name,
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "updated_at": format_mtime_utc(p),
        }
        for p in files
    ]

    if as_json:
        typer.echo(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    if not rows:
        console.print(
            f"No playbooks found in {settings.playbooks_dir}. "
            "Save one with [cyan]x-outlier playbooks save <dataset> --file <path>[/cyan]."
        )
        return

    table = Table(title=f"Local Playbooks ({settings.playbooks_dir})")
    table.add_column("Dataset", style="cyan", no_wrap=True)
    table.add_column("File")
    table.add_column("Size", justify="right")
    table.add_column("Updated (UTC)")

    for r in rows:
        table.add_row(
            str(r["name"]),
            str(r["filename"]),
            format_bytes(int(r["size_bytes"])),
            str(r["updated_at"]),
        )
    console.print(table)


@playbooks_app.callback(invoke_without_command=True)
def playbooks_callback(
    ctx: typer.Context,
    playbooks_dir: Annotated[
        Path | None,
        typer.Option("--playbooks-dir", help="Override default playbooks/ directory."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
) -> None:
    """List, inspect, locate, and save playbooks in playbooks/ (defaults to list)."""
    ctx.obj = {"playbooks_dir": playbooks_dir}
    if ctx.invoked_subcommand is None:
        _render_playbooks_list(playbooks_dir=playbooks_dir, as_json=as_json)


@playbooks_app.command("list")
def playbooks_list(
    ctx: typer.Context,
    playbooks_dir: Annotated[
        Path | None,
        typer.Option("--playbooks-dir", help="Override default playbooks/ directory."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
) -> None:
    """List locally saved playbooks in playbooks/."""
    effective_dir = ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
    _render_playbooks_list(playbooks_dir=effective_dir, as_json=as_json)


@playbooks_app.command("path")
def playbooks_path(
    ctx: typer.Context,
    dataset: Annotated[str, typer.Argument(help="Dataset/playbook name.")],
    playbooks_dir: Annotated[
        Path | None,
        typer.Option("--playbooks-dir", help="Override default playbooks/ directory."),
    ] = None,
) -> None:
    """Print the safe default path for a playbook in playbooks/."""
    effective_dir = ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
    settings = load_settings(playbooks_dir_override=effective_dir)
    try:
        target = settings.playbook_path(dataset, create_dir=False)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    typer.echo(str(target))


@playbooks_app.command("show")
def playbooks_show(
    ctx: typer.Context,
    dataset: Annotated[str, typer.Argument(help="Dataset/playbook name.")],
    playbooks_dir: Annotated[
        Path | None,
        typer.Option("--playbooks-dir", help="Override default playbooks/ directory."),
    ] = None,
) -> None:
    """Print a saved playbook from playbooks/."""
    effective_dir = ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
    settings = load_settings(playbooks_dir_override=effective_dir)
    try:
        target = settings.playbook_path(dataset, create_dir=False)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not target.exists():
        err_console.print(f"[red]Error:[/red] Playbook not found: {target}.")
        raise typer.Exit(code=1)

    typer.echo(target.read_text(encoding="utf-8"), nl=False)


@playbooks_app.command("save")
def playbooks_save(
    ctx: typer.Context,
    dataset: Annotated[str, typer.Argument(help="Dataset/playbook name.")],
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", help="Read playbook markdown from file (defaults to stdin)."),
    ] = None,
    playbooks_dir: Annotated[
        Path | None,
        typer.Option("--playbooks-dir", help="Override default playbooks/ directory."),
    ] = None,
) -> None:
    """Save a distilled playbook into playbooks/<dataset>.md from --file or stdin."""
    effective_dir = ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
    settings = load_settings(playbooks_dir_override=effective_dir)
    try:
        settings.playbook_path(dataset, create_dir=False)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if file is not None:
        src = file.expanduser()
        if not src.exists() or not src.is_file():
            err_console.print(f"[red]Error:[/red] Source file not found: {src}")
            raise typer.Exit(code=1)
        content = src.read_text(encoding="utf-8")
    else:
        if sys.stdin.isatty():
            err_console.print(
                "[red]Error:[/red] Provide playbook content via stdin or pass "
                "[cyan]--file <path>[/cyan]."
            )
            raise typer.Exit(code=2)
        content = sys.stdin.read()

    if not content.strip():
        err_console.print("[red]Error:[/red] Playbook content cannot be empty.")
        raise typer.Exit(code=2)

    try:
        target = settings.playbook_path(dataset, create_dir=True)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    normalized = content.rstrip() + "\n"
    target.write_text(normalized, encoding="utf-8")
    console.print(f"[green]Playbook saved to:[/green] {target}")
