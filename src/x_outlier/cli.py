"""Command-line interface for x-outlier."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from x_outlier.config import (
    REPORT_FORMAT_EXTENSIONS,
    LlmConfig,
    list_safe_artifacts,
    load_settings,
    resolve_artifact_path,
    validate_safe_dir,
)
from x_outlier.db import OutlierDB, validate_outlier_db
from x_outlier.demo import build_demo_data
from x_outlier.models import FetchRunSummary, UserRecord
from x_outlier.regions import RegionProfile, apply_region_to_query, get_region, load_regions
from x_outlier.report import render_report_json, render_report_markdown
from x_outlier.scoring import compute_comparative_stats, score_dataset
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
from x_outlier.x_client import XApiClient, XApiError

app = typer.Typer(
    name="x-outlier",
    help="Local-first X API v2 outlier detector and viral pattern analyzer.",
    no_args_is_help=True,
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
annotate_app = typer.Typer(
    name="annotate",
    help="Agent-in-the-loop semantic annotation (export -> classify -> import).",
    no_args_is_help=True,
)
app.add_typer(reports_app, name="reports")
app.add_typer(playbooks_app, name="playbooks")
app.add_typer(annotate_app, name="annotate")
console = Console()
err_console = Console(stderr=True)


def _open_db(db_path: Path | None) -> OutlierDB:
    settings = load_settings(db_path_override=db_path)
    db = OutlierDB(settings.db_path)
    db.init_schema()
    return db


def _score_and_save(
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


def _parse_accounts(raw: str | None) -> list[str]:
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


def _resolve_region(code: str | None) -> RegionProfile | None:
    if not code:
        return None
    try:
        return get_region(code)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc


def _build_effective_query(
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


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def _format_mtime_utc(path: Path) -> str:
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _ctx_dir_override(ctx: typer.Context, key: str, override: Path | None) -> Path | None:
    if override is not None:
        return override
    if isinstance(ctx.obj, dict):
        return ctx.obj.get(key)
    return None


@app.command()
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


@app.command()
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


@app.command()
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
    region_profile = _resolve_region(region_code)

    users, posts = build_demo_data(lang=lang_norm)

    with _open_db(db) as database:
        dataset_id = database.get_or_create_dataset(
            dataset_name,
            description=f"Synthetic {lang_norm.upper()} demo dataset (zero API cost)",
            source_type="demo",
            region=region_profile.code if region_profile else None,
        )
        database.upsert_users(users)
        total, inserted = database.upsert_posts(dataset_id, posts)
        _score_and_save(database, dataset_id, region=region_profile)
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


@app.command()
def datasets(
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
) -> None:
    """List locally cached datasets."""
    with _open_db(db) as database:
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


@app.command()
def estimate(
    query: Annotated[str | None, typer.Option("--query", "-q", help="X search query.")] = None,
    accounts: Annotated[
        str | None,
        typer.Option("--accounts", "-a", help="Comma-separated @usernames."),
    ] = None,
    region: Annotated[
        str | None, typer.Option("--region", "-r", help="Regional profile code.")
    ] = None,
    max_posts: Annotated[
        int, typer.Option("--max-posts", help="Max posts for query search.")
    ] = 100,
    posts_per_account: Annotated[
        int,
        typer.Option("--posts-per-account", help="Max posts per account when using --accounts."),
    ] = 50,
    exclude_retweets: Annotated[bool, typer.Option(help="Exclude retweets from query.")] = True,
    exclude_replies: Annotated[bool, typer.Option(help="Exclude replies from query.")] = True,
    live_count: Annotated[
        bool,
        typer.Option(
            "--live-count",
            help="Call GET /2/tweets/counts/recent ($0.005) for exact 7-day volume.",
        ),
    ] = False,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
) -> None:
    """Estimate X API pay-per-use cost BEFORE fetching posts."""
    if bool(query) == bool(accounts):
        err_console.print("[red]Error:[/red] Provide exactly one of --query or --accounts.")
        raise typer.Exit(code=2)

    settings = load_settings(db_path_override=db)
    pricing = settings.pricing
    region_profile = _resolve_region(region)

    if query:
        effective_query = _build_effective_query(
            query,
            region=region_profile,
            exclude_retweets=exclude_retweets,
            exclude_replies=exclude_replies,
        )
        recent_total: int | None = None
        count_requests = 0

        if live_count:
            if not settings.bearer_token:
                err_console.print("[red]Error:[/red] --live-count requires X_BEARER_TOKEN in .env.")
                raise typer.Exit(code=1)
            try:
                with XApiClient(settings.bearer_token, pricing=pricing) as client:
                    count_resp = client.count_recent(effective_query)
            except XApiError as exc:
                err_console.print(f"[red]{exc}[/red]")
                raise typer.Exit(code=1) from exc

            count_requests = 1
            meta = count_resp.get("meta") or {}
            recent_total = int(meta.get("total_tweet_count", 0) or 0)
            with _open_db(db) as database:
                database.record_fetch_run(
                    None,
                    FetchRunSummary(
                        endpoint="/2/tweets/counts/recent",
                        query_or_target=effective_query,
                        counts_requests=1,
                        estimated_cost_usd=pricing.estimate_fetch(count_requests=1),
                        status="completed",
                        notes=f"total_tweet_count={recent_total}",
                    ),
                )

        planned_posts = min(max_posts, recent_total) if recent_total is not None else max_posts
        # Typical search returns ~0.75 unique authors per post; worst case is 1 unique author/post.
        expected_users = int(round(planned_posts * 0.75))
        worst_case_users = planned_posts

        expected_cost = pricing.estimate_fetch(
            posts=planned_posts,
            users=expected_users,
            count_requests=count_requests,
        )
        worst_case_cost = pricing.estimate_fetch(
            posts=planned_posts,
            users=worst_case_users,
            count_requests=count_requests,
        )

        payload = {
            "mode": "query",
            "effective_query": effective_query,
            "region": region_profile.code if region_profile else None,
            "recent_7d_total": recent_total,
            "planned_posts": planned_posts,
            "expected_unique_users": expected_users,
            "worst_case_unique_users": worst_case_users,
            "unit_rates_usd": {
                "post_read": pricing.post_read,
                "user_read": pricing.user_read,
                "count_request": pricing.count_request,
            },
            "estimated_cost_usd": expected_cost,
            "worst_case_cost_usd": worst_case_cost,
        }
    else:
        handle_list = _parse_accounts(accounts)
        if not handle_list:
            err_console.print("[red]Error:[/red] No valid account handles provided.")
            raise typer.Exit(code=2)

        with _open_db(db) as database:
            cached = database.get_cached_users_by_usernames(handle_list)

        uncached_count = sum(1 for h in handle_list if h.lower() not in cached)
        planned_posts = len(handle_list) * posts_per_account
        expected_cost = pricing.estimate_fetch(posts=planned_posts, users=uncached_count)
        worst_case_cost = pricing.estimate_fetch(posts=planned_posts, users=len(handle_list))

        payload = {
            "mode": "accounts",
            "accounts": handle_list,
            "cached_users": len(handle_list) - uncached_count,
            "uncached_users": uncached_count,
            "posts_per_account": posts_per_account,
            "planned_posts": planned_posts,
            "unit_rates_usd": {
                "post_read": pricing.post_read,
                "user_read": pricing.user_read,
            },
            "estimated_cost_usd": expected_cost,
            "worst_case_cost_usd": worst_case_cost,
        }

    if as_json:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    lines = [f"[bold]Mode:[/bold] {payload['mode']}"]
    if payload["mode"] == "query":
        lines.append(f"[bold]Effective query:[/bold] {payload['effective_query']}")
        if payload["recent_7d_total"] is not None:
            lines.append(f"[bold]Live 7-day volume:[/bold] {payload['recent_7d_total']:,} posts")
        lines.append(
            f"[bold]Planned posts:[/bold] {payload['planned_posts']} "
            f"(~{payload['expected_unique_users']}–"
            f"{payload['worst_case_unique_users']} authors via expansion)"
        )
    else:
        lines.append(
            f"[bold]Accounts:[/bold] {len(payload['accounts'])} "
            f"(cached: {payload['cached_users']}, lookup needed: {payload['uncached_users']})"
        )
        lines.append(f"[bold]Planned posts:[/bold] up to {payload['planned_posts']}")

    lines.append(
        f"[bold]Estimated cost:[/bold] [yellow]${payload['estimated_cost_usd']:.3f}[/yellow] "
        f"(worst-case ceiling: [bold]${payload['worst_case_cost_usd']:.3f}[/bold])"
    )
    console.print(Panel.fit("\n".join(lines), title="X API Cost Estimate (Pay-Per-Use)"))


@app.command()
def fetch(
    dataset: Annotated[str, typer.Option("--dataset", "-d", help="Target dataset slug.")],
    query: Annotated[str | None, typer.Option("--query", "-q", help="X search query.")] = None,
    accounts: Annotated[
        str | None,
        typer.Option("--accounts", "-a", help="Comma-separated @usernames."),
    ] = None,
    region: Annotated[
        str | None, typer.Option("--region", "-r", help="Regional profile code.")
    ] = None,
    description: Annotated[str, typer.Option("--description", help="Dataset description.")] = "",
    max_posts: Annotated[
        int | None, typer.Option("--max-posts", help="Max posts for query mode.")
    ] = None,
    posts_per_account: Annotated[
        int,
        typer.Option("--posts-per-account", help="Max posts per account in --accounts mode."),
    ] = 50,
    max_cost: Annotated[
        float | None,
        typer.Option("--max-cost", help="Hard USD budget ceiling for this run."),
    ] = None,
    sort_order: Annotated[
        str,
        typer.Option("--sort", help="Search sort order: relevancy or recency."),
    ] = "relevancy",
    min_age_hours: Annotated[
        float,
        typer.Option(
            "--min-age-hours",
            help="Exclude posts newer than N hours (sets end_time so posts have matured).",
        ),
    ] = 0.0,
    exclude_retweets: Annotated[bool, typer.Option(help="Exclude retweets.")] = True,
    exclude_replies: Annotated[bool, typer.Option(help="Exclude replies.")] = True,
    incremental: Annotated[
        bool,
        typer.Option(
            "--incremental", help="In --accounts mode, fetch only posts newer than cached."
        ),
    ] = True,
    refresh_users: Annotated[
        bool,
        typer.Option(
            "--refresh-users", help="Ignore 24h local user cache when looking up accounts."
        ),
    ] = False,
    auto_score: Annotated[
        bool,
        typer.Option("--auto-score/--no-auto-score", help="Score dataset immediately after fetch."),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show plan and estimated cost without calling X API."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip interactive confirmation prompt."),
    ] = False,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Fetch posts via official X API v2 into local SQLite cache with strict budget caps."""
    if bool(query) == bool(accounts):
        err_console.print("[red]Error:[/red] Provide exactly one of --query or --accounts.")
        raise typer.Exit(code=2)

    if sort_order not in ("relevancy", "recency"):
        err_console.print("[red]Error:[/red] --sort must be 'relevancy' or 'recency'.")
        raise typer.Exit(code=2)

    if min_age_hours < 0:
        err_console.print("[red]Error:[/red] --min-age-hours must be >= 0.")
        raise typer.Exit(code=2)

    end_time_iso: str | None = None
    if min_age_hours > 0:
        end_dt = datetime.now(UTC) - timedelta(hours=min_age_hours)
        end_time_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    settings = load_settings(db_path_override=db)
    pricing = settings.pricing
    budget_limit = max_cost if max_cost is not None else settings.default_max_cost_usd
    post_limit = max_posts if max_posts is not None else settings.default_max_posts
    region_profile = _resolve_region(region)

    if query:
        effective_query = _build_effective_query(
            query,
            region=region_profile,
            exclude_retweets=exclude_retweets,
            exclude_replies=exclude_replies,
        )
        est_cost = pricing.estimate_fetch(posts=post_limit, users=int(round(post_limit * 0.75)))
        age_line = (
            f"\nMin post age: {min_age_hours:g}h (end_time={end_time_iso})"
            if end_time_iso
            else ""
        )
        relevancy_note = (
            "\n[dim]Tip: --sort relevancy biases baselines upward; pass --min-age-hours 6 "
            "or use --accounts for unbiased baselines.[/dim]"
            if sort_order == "relevancy" and min_age_hours == 0
            else ""
        )
        plan_text = (
            f"Dataset: [bold]{dataset}[/bold]\n"
            f"Endpoint: GET /2/tweets/search/recent\n"
            f"Query: [cyan]{effective_query}[/cyan]\n"
            f"Max posts: {post_limit} | Hard budget cap: [bold]${budget_limit:.2f}[/bold]\n"
            f"Est. cost (if full): ~${est_cost:.3f}"
            f"{age_line}{relevancy_note}"
        )
    else:
        handle_list = _parse_accounts(accounts)
        if not handle_list:
            err_console.print("[red]Error:[/red] No valid handles provided.")
            raise typer.Exit(code=2)
        est_cost = pricing.estimate_fetch(
            posts=len(handle_list) * posts_per_account,
            users=len(handle_list),
        )
        age_line = (
            f"\nMin post age: {min_age_hours:g}h (end_time={end_time_iso})"
            if end_time_iso
            else ""
        )
        plan_text = (
            f"Dataset: [bold]{dataset}[/bold]\n"
            f"Endpoints: GET /2/users/by + GET /2/users/{{id}}/tweets\n"
            f"Accounts ({len(handle_list)}): {', '.join('@' + h for h in handle_list)}\n"
            f"Posts/account: {posts_per_account} | Incremental: {incremental}\n"
            f"Hard budget cap: [bold]${budget_limit:.2f}[/bold] | Upper est: ~${est_cost:.3f}"
            f"{age_line}"
        )

    console.print(Panel.fit(plan_text, title="Fetch Plan"))

    if dry_run:
        console.print("[yellow]Dry run complete — zero API calls made.[/yellow]")
        return

    if not settings.bearer_token:
        err_console.print(
            "[red]Error:[/red] X_BEARER_TOKEN is not set. Add it to .env, "
            "or run [cyan]x-outlier demo[/cyan] to test locally at $0."
        )
        raise typer.Exit(code=1)

    if not yes:
        confirmed = typer.confirm("Proceed with live official X API v2 fetch?", default=False)
        if not confirmed:
            console.print("Aborted — zero API calls made.")
            raise typer.Exit(code=0)

    with _open_db(db) as database, XApiClient(settings.bearer_token, pricing=pricing) as client:
        source_type = "query" if query else "accounts"
        dataset_id = database.get_or_create_dataset(
            dataset,
            description=description or (query or f"Accounts: {accounts}"),
            source_type=source_type,
            region=region_profile.code if region_profile else None,
        )

        if query:
            try:
                res = client.search_recent(
                    effective_query,
                    max_posts=post_limit,
                    max_cost_usd=budget_limit,
                    sort_order=sort_order,
                    end_time=end_time_iso,
                )
            except XApiError as exc:
                database.record_fetch_run(
                    dataset_id,
                    FetchRunSummary(
                        endpoint="/2/tweets/search/recent",
                        query_or_target=effective_query,
                        status="error",
                        notes=str(exc),
                    ),
                )
                err_console.print(f"[red]{exc}[/red]")
                raise typer.Exit(code=1) from exc

            database.upsert_users(res.users)
            total_linked, newly_inserted = database.upsert_posts(dataset_id, res.posts)
            status = "budget_capped" if res.budget_capped else "completed"
            database.record_fetch_run(
                dataset_id,
                FetchRunSummary(
                    endpoint="/2/tweets/search/recent",
                    query_or_target=effective_query,
                    posts_fetched=res.posts_billed,
                    new_posts_inserted=newly_inserted,
                    users_fetched=res.users_billed,
                    estimated_cost_usd=res.estimated_cost_usd,
                    status=status,
                    notes=f"pages={res.pages_fetched}",
                ),
            )
            console.print(
                f"[green]Fetched {total_linked} posts[/green] (new: {newly_inserted}, "
                f"users: {len(res.users)}) | Est. cost: [bold]${res.estimated_cost_usd:.3f}[/bold]"
                + (" [yellow](stopped at budget cap)[/yellow]" if res.budget_capped else "")
            )
        else:
            cached_map = (
                {} if refresh_users else database.get_cached_users_by_usernames(handle_list)
            )
            to_lookup = [h for h in handle_list if h.lower() not in cached_map]

            resolved_users: list[UserRecord] = list(cached_map.values())
            spent_usd = 0.0
            users_billed = 0

            if to_lookup:
                lookup_est = pricing.estimate_fetch(users=len(to_lookup))
                if lookup_est > budget_limit:
                    err_console.print(
                        f"[red]Error:[/red] Looking up {len(to_lookup)} uncached users "
                        f"costs ~${lookup_est:.3f}, exceeding --max-cost ${budget_limit:.2f}."
                    )
                    raise typer.Exit(code=1)
                try:
                    fetched_users, lookup_cost = client.lookup_users(to_lookup)
                except XApiError as exc:
                    err_console.print(f"[red]{exc}[/red]")
                    raise typer.Exit(code=1) from exc

                database.upsert_users(fetched_users)
                resolved_users.extend(fetched_users)
                spent_usd += lookup_cost
                users_billed += len(fetched_users)

            exclude_parts = []
            if exclude_retweets:
                exclude_parts.append("retweets")
            if exclude_replies:
                exclude_parts.append("replies")
            exclude_param = ",".join(exclude_parts)

            total_posts_fetched = 0
            total_new_posts = 0
            any_budget_capped = False

            for user in resolved_users:
                remaining_budget = round(budget_limit - spent_usd, 6)
                if remaining_budget < pricing.estimate_fetch(posts=5):
                    any_budget_capped = True
                    break

                since_id = database.get_latest_post_id_for_author(user.id) if incremental else None
                try:
                    res = client.fetch_user_tweets(
                        user,
                        max_posts=posts_per_account,
                        max_cost_usd=remaining_budget,
                        exclude=exclude_param,
                        since_id=since_id,
                        end_time=end_time_iso,
                    )
                except XApiError as exc:
                    err_console.print(f"[yellow]Warning (@{user.username}):[/yellow] {exc}")
                    continue

                _, newly_inserted = database.upsert_posts(dataset_id, res.posts)
                total_posts_fetched += res.posts_billed
                total_new_posts += newly_inserted
                spent_usd = round(spent_usd + res.estimated_cost_usd, 6)
                if res.budget_capped:
                    any_budget_capped = True

            status = "budget_capped" if any_budget_capped else "completed"
            database.record_fetch_run(
                dataset_id,
                FetchRunSummary(
                    endpoint="/2/users/{id}/tweets",
                    query_or_target=",".join(handle_list),
                    posts_fetched=total_posts_fetched,
                    new_posts_inserted=total_new_posts,
                    users_fetched=users_billed,
                    estimated_cost_usd=spent_usd,
                    status=status,
                    notes=f"resolved_users={len(resolved_users)}",
                ),
            )
            console.print(
                f"[green]Fetched {total_posts_fetched} posts[/green] across "
                f"{len(resolved_users)} accounts (new: {total_new_posts}) | "
                f"Est. cost: [bold]${spent_usd:.3f}[/bold]"
                + (" [yellow](stopped at budget cap)[/yellow]" if any_budget_capped else "")
            )

        if auto_score:
            scores = _score_and_save(database, dataset_id, region=region_profile)
            outlier_cnt = sum(1 for s in scores if s.tier == "outlier")
            console.print(
                f"Scored {len(scores)} posts locally ($0) → "
                f"[bold green]{outlier_cnt} outliers[/bold green]."
            )


@app.command()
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
    with _open_db(db) as database:
        ds = database.get_dataset(dataset)
        if ds is None:
            err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
            raise typer.Exit(code=1)

        region_code = region or ds.get("region")
        region_profile = _resolve_region(region_code) if region_code else None

        scores = _score_and_save(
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
            str(trait["confidence"]),
        )
    console.print(lift_table)

    cov = stats.get("annotation_coverage") or {}
    if cov.get("llm_annotated_posts", 0) > 0:
        console.print(
            f"[dim]Semantic annotations (LLM): {cov['llm_annotated_posts']}/"
            f"{cov['total_posts']} posts ({cov['coverage_pct']}%)[/dim]"
        )


def _load_or_init_scored_dataset(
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
        region_profile = _resolve_region(ds["region"]) if ds.get("region") else None
        scores = _score_and_save(database, dataset_id, region=region_profile)
        if not scores:
            err_console.print(f"[yellow]Dataset '{dataset}' has no non-retweet posts.[/yellow]")
            raise typer.Exit(code=1)
        scored = database.get_scored_posts(dataset_id)
    return ds, scored


@annotate_app.command("status")
def annotate_status(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    as_json: Annotated[bool, typer.Option("--json", help="Output JSON.")] = False,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Show cached LLM semantic annotation coverage for a dataset."""
    with _open_db(db) as database:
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

    with _open_db(db) as database:
        _, scored = _load_or_init_scored_dataset(database, dataset)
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

    with _open_db(db) as database:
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
            region_profile = _resolve_region(ds["region"]) if ds.get("region") else None
            scores = _score_and_save(database, dataset_id, region=region_profile)
            outlier_cnt = sum(1 for s in scores if s.tier == "outlier")
            console.print(
                f"Re-scored {len(scores)} posts locally ($0) → "
                f"[bold green]{outlier_cnt} outliers[/bold green]."
            )


@app.command()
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

    with _open_db(db) as database:
        ds, scored = _load_or_init_scored_dataset(database, dataset)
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
            region_profile = _resolve_region(ds["region"]) if ds.get("region") else None
            scores = _score_and_save(database, dataset_id, region=region_profile)
            outlier_cnt = sum(1 for s in scores if s.tier == "outlier")
            console.print(
                f"Re-scored {len(scores)} posts locally ($0) → "
                f"[bold green]{outlier_cnt} outliers[/bold green]."
            )


@app.command()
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

    with _open_db(db) as database:
        ds = database.get_dataset(dataset)
        if ds is None:
            err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
            raise typer.Exit(code=1)

        scored = database.get_scored_posts(int(ds["id"]))
        if not scored:
            region_profile = _resolve_region(ds["region"]) if ds.get("region") else None
            scores = _score_and_save(database, int(ds["id"]), region=region_profile)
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
            "updated_at": _format_mtime_utc(p),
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
            _format_bytes(int(r["size_bytes"])),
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
    effective_dir = _ctx_dir_override(ctx, "reports_dir", reports_dir)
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

    effective_dir = _ctx_dir_override(ctx, "reports_dir", reports_dir)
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
    effective_dir = _ctx_dir_override(ctx, "reports_dir", reports_dir)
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
            "updated_at": _format_mtime_utc(p),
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
            _format_bytes(int(r["size_bytes"])),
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
    effective_dir = _ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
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
    effective_dir = _ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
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
    effective_dir = _ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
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
    effective_dir = _ctx_dir_override(ctx, "playbooks_dir", playbooks_dir)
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


@app.command()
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
    with _open_db(db) as database:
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


@app.command()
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
            _format_bytes(dir_bytes),
            ", ".join(sample_names) or "(empty directory)",
        )

    console.print(table)
    console.print(
        f"Total to remove: [bold red]{len(target_dirs)} directories[/bold red], "
        f"[bold]{total_files} files[/bold] ({_format_bytes(total_bytes)})."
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
        f"({total_files} files, {_format_bytes(total_bytes)}) from {workspace}."
    )


if __name__ == "__main__":
    app()
