"""Command-line interface for Outlier."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from outlier.config import load_settings
from outlier.db import OutlierDB, validate_outlier_db
from outlier.demo import build_demo_data
from outlier.models import FetchRunSummary, UserRecord
from outlier.regions import RegionProfile, apply_region_to_query, get_region, load_regions
from outlier.report import render_report_json, render_report_markdown
from outlier.scoring import compute_comparative_stats, score_dataset
from outlier.x_client import XApiClient, XApiError

app = typer.Typer(
    name="outlier",
    help="Local-first X API v2 outlier detector and viral pattern analyzer.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


def _open_db(db_path: Path | None) -> OutlierDB:
    settings = load_settings(db_path_override=db_path)
    db = OutlierDB(settings.db_path)
    db.init_schema()
    return db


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


@app.command()
def init(
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Initialize local SQLite database and .env template in the current directory."""
    settings = load_settings(db_path_override=db)
    with OutlierDB(settings.db_path) as database:
        database.init_schema()

    cwd_env = settings.workspace_dir / ".env"
    home_env = settings.home_dir / ".env"
    example_path = settings.home_dir / ".env.example"
    created_env = False
    if not cwd_env.exists() and not home_env.exists() and example_path.exists():
        shutil.copyfile(example_path, cwd_env)
        created_env = True

    console.print(f"[green]Initialized SQLite database:[/green] {settings.db_path}")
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
    console.print("  1. Test everything locally at $0:  [cyan]outlier demo[/cyan]")
    console.print("  2. Inspect the generated report:   [cyan]outlier report demo-tech-es[/cyan]")
    console.print(
        "  3. Add X_BEARER_TOKEN to .env and run [cyan]outlier estimate --query '...'[/cyan]"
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
        items = database.get_dataset_posts(dataset_id)
        scores = score_dataset(dataset_id, items, region=region_profile)
        database.save_scores(dataset_id, scores)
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
            f"Run [cyan]outlier score {dataset_name}[/cyan] or "
            f"[cyan]outlier report {dataset_name}[/cyan]",
            title="Outlier Demo",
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
            "No datasets found. Run [cyan]outlier demo[/cyan] or [cyan]outlier fetch[/cyan]."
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
        plan_text = (
            f"Dataset: [bold]{dataset}[/bold]\n"
            f"Endpoint: GET /2/tweets/search/recent\n"
            f"Query: [cyan]{effective_query}[/cyan]\n"
            f"Max posts: {post_limit} | Hard budget cap: [bold]${budget_limit:.2f}[/bold]\n"
            f"Est. cost (if full): ~${est_cost:.3f}"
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
        plan_text = (
            f"Dataset: [bold]{dataset}[/bold]\n"
            f"Endpoints: GET /2/users/by + GET /2/users/{{id}}/tweets\n"
            f"Accounts ({len(handle_list)}): {', '.join('@' + h for h in handle_list)}\n"
            f"Posts/account: {posts_per_account} | Incremental: {incremental}\n"
            f"Hard budget cap: [bold]${budget_limit:.2f}[/bold] | Upper est: ~${est_cost:.3f}"
        )

    console.print(Panel.fit(plan_text, title="Fetch Plan"))

    if dry_run:
        console.print("[yellow]Dry run complete — zero API calls made.[/yellow]")
        return

    if not settings.bearer_token:
        err_console.print(
            "[red]Error:[/red] X_BEARER_TOKEN is not set. Add it to .env, "
            "or run [cyan]outlier demo[/cyan] to test locally at $0."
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
            items = database.get_dataset_posts(dataset_id)
            scores = score_dataset(dataset_id, items, region=region_profile)
            database.save_scores(dataset_id, scores)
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

        items = database.get_dataset_posts(int(ds["id"]))
        if not items:
            err_console.print(f"[yellow]Dataset '{dataset}' has no non-retweet posts.[/yellow]")
            raise typer.Exit(code=0)

        scores = score_dataset(
            int(ds["id"]),
            items,
            region=region_profile,
            outlier_threshold=threshold,
        )
        database.save_scores(int(ds["id"]), scores)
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
            f"@{item.author.username}",
            f"{item.author.followers_count:,}",
            str(item.post.like_count),
            str(item.post.bookmark_count),
            hook,
        )
    console.print(top_table)

    lift_table = Table(title="Strongest Structural Lifts (Outliers vs Baseline)")
    lift_table.add_column("Trait")
    lift_table.add_column("Outliers", justify="right")
    lift_table.add_column("Baseline", justify="right")
    lift_table.add_column("Delta", justify="right")

    for trait in stats["trait_lifts"][:7]:
        delta = trait["delta_pp"]
        color = "green" if delta > 0 else ("red" if delta < 0 else "white")
        sign = "+" if delta > 0 else ""
        lift_table.add_row(
            trait["label"],
            f"{trait['outlier_pct']}%",
            f"{trait['baseline_pct']}%",
            f"[{color}]{sign}{delta} pp[/{color}]",
        )
    console.print(lift_table)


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
    anonymize: Annotated[
        bool,
        typer.Option("--anonymize/--no-anonymize", help="Anonymize handles in exported report."),
    ] = True,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Write report to file.")] = None,
    db: Annotated[Path | None, typer.Option("--db", help="SQLite database path.")] = None,
) -> None:
    """Export a sanitized, prompt-injection-hardened analysis report for agents or humans."""
    fmt_norm = fmt.strip().lower()
    if fmt_norm not in ("markdown", "json"):
        err_console.print("[red]Error:[/red] --format must be 'markdown' or 'json'.")
        raise typer.Exit(code=2)

    with _open_db(db) as database:
        ds = database.get_dataset(dataset)
        if ds is None:
            err_console.print(f"[red]Error:[/red] Dataset '{dataset}' not found.")
            raise typer.Exit(code=1)

        scored = database.get_scored_posts(int(ds["id"]))
        if not scored:
            items = database.get_dataset_posts(int(ds["id"]))
            if not items:
                err_console.print(f"[yellow]Dataset '{dataset}' has no posts.[/yellow]")
                raise typer.Exit(code=1)
            region_profile = _resolve_region(ds["region"]) if ds.get("region") else None
            scores = score_dataset(int(ds["id"]), items, region=region_profile)
            database.save_scores(int(ds["id"]), scores)
            scored = database.get_scored_posts(int(ds["id"]))

    if fmt_norm == "json":
        rendered = render_report_json(
            dataset=ds,
            scored=scored,
            top_n=top,
            baseline_n=baseline,
            anonymize=anonymize,
        )
    else:
        rendered = render_report_markdown(
            dataset=ds,
            scored=scored,
            top_n=top,
            baseline_n=baseline,
            anonymize=anonymize,
        )

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        console.print(f"[green]Report written to:[/green] {out}")
    else:
        typer.echo(rendered)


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
    cwd is the repo itself) and verifies that data/outlier.db carries Outlier's SQLite
    application_id before touching anything.
    """
    settings = load_settings()
    workspace = settings.workspace_dir

    if settings.db_path.is_relative_to(settings.data_dir):
        db_to_validate = settings.db_path
    else:
        db_to_validate = settings.data_dir / "outlier.db"

    valid_db, reason = validate_outlier_db(db_to_validate)
    if not valid_db:
        err_console.print(f"[red]Refusing to wipe {workspace}:[/red] {reason}")
        err_console.print(
            "Run [cyan]outlier wipe[/cyan] from an Outlier workspace containing a valid "
            "SQLite database stamped by Outlier."
        )
        raise typer.Exit(code=1)

    candidates = [settings.data_dir, settings.reports_dir, settings.playbooks_dir]
    target_dirs: list[Path] = []
    for directory in candidates:
        if directory.is_symlink():
            err_console.print(
                f"[red]Refusing to wipe {workspace}:[/red] {directory} is a symlink."
            )
            raise typer.Exit(code=1)
        if directory.exists():
            if not directory.is_dir():
                err_console.print(
                    f"[red]Refusing to wipe {workspace}:[/red] {directory} is not a directory."
                )
                raise typer.Exit(code=1)
            target_dirs.append(directory)

    table = Table(title=f"Outlier Wipe Preview ({workspace})")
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
