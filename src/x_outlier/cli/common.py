"""Shared CLI helpers, Rich consoles, and database/scoring wrappers."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import typer
from rich.console import Console

from x_outlier.config import load_settings
from x_outlier.db import OutlierDB
from x_outlier.regions import RegionProfile, apply_region_to_query, get_region
from x_outlier.scoring import score_dataset
from x_outlier.semantic import ANNOTATION_SCHEMA_VERSION, post_text_hash

console = Console()
err_console = Console(stderr=True)


def open_db(db_path: Path | None) -> OutlierDB:
    settings = load_settings(db_path_override=db_path)
    db = OutlierDB(settings.db_path)
    db.init_schema()
    return db


def score_and_save(
    database: OutlierDB,
    dataset_id: int,
    *,
    region: RegionProfile | None,
    outlier_threshold: float = 2.2,
) -> list:
    items = database.get_dataset_posts(dataset_id)
    if not items:
        return []
    author_history = database.get_author_historical_posts([it.author.id for it in items])
    raw_annotations = database.get_annotations_for_posts(
        [it.post.id for it in items],
        schema_version=ANNOTATION_SCHEMA_VERSION,
    )
    # Only apply annotations whose text_hash still matches the stored post text.
    valid_annotations = {
        it.post.id: raw_annotations[it.post.id].annotation
        for it in items
        if it.post.id in raw_annotations
        and raw_annotations[it.post.id].text_hash == post_text_hash(it.post.text)
    }
    scores = score_dataset(
        dataset_id,
        items,
        region=region,
        outlier_threshold=outlier_threshold,
        author_history=author_history,
        annotations=valid_annotations or None,
    )
    database.save_scores(dataset_id, scores)
    return scores


def load_or_init_scored_dataset(
    database: OutlierDB,
    dataset: str,
) -> tuple[dict, list]:
    ds = database.get_dataset(dataset)
    if ds is None:
        err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
        raise typer.Exit(code=1)

    dataset_id = int(ds["id"])
    scored = database.get_scored_posts(dataset_id)
    if not scored:
        region_profile = resolve_region(ds["region"]) if ds.get("region") else None
        scores = score_and_save(database, dataset_id, region=region_profile)
        if not scores:
            err_console.print(f"[yellow]Dataset '{dataset}' has no non-retweet posts.[/yellow]")
            raise typer.Exit(code=1)
        scored = database.get_scored_posts(dataset_id)
    return ds, scored


def parse_accounts(raw: str | None) -> list[str]:
    if not raw:
        return []
    seen: set[str] = set()
    accounts: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip().lstrip("@")
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            accounts.append(cleaned)
    return accounts


def resolve_region(code: str | None) -> RegionProfile | None:
    if not code:
        return None
    try:
        return get_region(code)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc


def build_effective_query(
    query: str,
    *,
    region: RegionProfile | None,
    exclude_retweets: bool,
    exclude_replies: bool,
) -> str:
    q = apply_region_to_query(query, region)
    if exclude_retweets and "-is:retweet" not in q.lower():
        q = f"{q} -is:retweet"
    if exclude_replies and "-is:reply" not in q.lower():
        q = f"{q} -is:reply"
    return q.strip()


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def format_mtime_utc(path: Path) -> str:
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def ctx_dir_override(ctx: typer.Context, key: str, override: Path | None) -> Path | None:
    if override is not None:
        return override
    if isinstance(ctx.obj, dict):
        return ctx.obj.get(key)
    return None
