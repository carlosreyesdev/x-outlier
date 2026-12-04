"""Command-line interface package for x-outlier."""

from __future__ import annotations

import typer

from x_outlier.cli.annotate import annotate_app, enrich
from x_outlier.cli.artifacts import playbooks_app, reports_app
from x_outlier.cli.fetch import estimate, fetch
from x_outlier.cli.scoring import report, score
from x_outlier.cli.workspace import datasets, demo, init, regions, usage, wipe

app = typer.Typer(
    name="x-outlier",
    help="Local-first X API v2 outlier detector and viral pattern analyzer.",
    no_args_is_help=True,
)

app.command()(init)
app.command()(regions)
app.command()(demo)
app.command()(datasets)
app.command()(estimate)
app.command()(fetch)
app.command()(score)
app.command()(enrich)
app.command()(report)
app.command()(usage)
app.command()(wipe)

app.add_typer(reports_app, name="reports")
app.add_typer(playbooks_app, name="playbooks")
app.add_typer(annotate_app, name="annotate")

__all__ = ["annotate_app", "app", "playbooks_app", "reports_app"]

if __name__ == "__main__":
    app()
