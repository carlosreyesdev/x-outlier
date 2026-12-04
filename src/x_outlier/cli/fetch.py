"""Data collection & cost estimation CLI commands: estimate, fetch."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.panel import Panel

from x_outlier.cli.common import (
    build_effective_query,
    console,
    err_console,
    open_db,
    parse_accounts,
    resolve_region,
    score_and_save,
)
from x_outlier.config import load_settings
from x_outlier.models import FetchRunSummary, UserRecord
from x_outlier.x_client import XApiClient, XApiError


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
    include_quoted: Annotated[
        bool,
        typer.Option(
            "--include-quoted",
            help="Expand referenced quoted posts (adds billed post reads for each quoted post).",
        ),
    ] = False,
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
    region_profile = resolve_region(region)

    if query:
        effective_query = build_effective_query(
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
            with open_db(db) as database:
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
        expected_quoted = int(round(planned_posts * 0.25)) if include_quoted else 0
        worst_case_quoted = planned_posts if include_quoted else 0

        expected_cost = pricing.estimate_fetch(
            posts=planned_posts + expected_quoted,
            users=expected_users,
            count_requests=count_requests,
        )
        worst_case_cost = pricing.estimate_fetch(
            posts=planned_posts + worst_case_quoted,
            users=worst_case_users,
            count_requests=count_requests,
        )

        payload = {
            "mode": "query",
            "effective_query": effective_query,
            "region": region_profile.code if region_profile else None,
            "recent_7d_total": recent_total,
            "planned_posts": planned_posts,
            "include_quoted": include_quoted,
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
        handle_list = parse_accounts(accounts)
        if not handle_list:
            err_console.print("[red]Error:[/red] No valid account handles provided.")
            raise typer.Exit(code=2)

        with open_db(db) as database:
            cached = database.get_cached_users_by_usernames(handle_list)

        uncached_count = sum(1 for h in handle_list if h.lower() not in cached)
        planned_posts = len(handle_list) * posts_per_account
        expected_quoted = int(round(planned_posts * 0.25)) if include_quoted else 0
        worst_case_quoted = planned_posts if include_quoted else 0
        expected_cost = pricing.estimate_fetch(
            posts=planned_posts + expected_quoted,
            users=uncached_count,
        )
        worst_case_cost = pricing.estimate_fetch(
            posts=planned_posts + worst_case_quoted,
            users=len(handle_list),
        )

        payload = {
            "mode": "accounts",
            "accounts": handle_list,
            "cached_users": len(handle_list) - uncached_count,
            "uncached_users": uncached_count,
            "posts_per_account": posts_per_account,
            "planned_posts": planned_posts,
            "include_quoted": include_quoted,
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
    include_quoted: Annotated[
        bool,
        typer.Option(
            "--include-quoted",
            help="Expand referenced quoted posts (adds billed post reads for each quoted post).",
        ),
    ] = False,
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
    region_profile = resolve_region(region)

    if query:
        effective_query = build_effective_query(
            query,
            region=region_profile,
            exclude_retweets=exclude_retweets,
            exclude_replies=exclude_replies,
        )
        est_quoted = int(round(post_limit * 0.25)) if include_quoted else 0
        worst_quoted = post_limit if include_quoted else 0
        est_cost = pricing.estimate_fetch(
            posts=post_limit + est_quoted,
            users=int(round(post_limit * 0.75)),
        )
        worst_cost = pricing.estimate_fetch(posts=post_limit + worst_quoted, users=post_limit)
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
            f"Est. cost (if full): ~${est_cost:.3f} (worst-case: ${worst_cost:.3f})"
            f"{age_line}{relevancy_note}"
        )
    else:
        handle_list = parse_accounts(accounts)
        if not handle_list:
            err_console.print("[red]Error:[/red] No valid handles provided.")
            raise typer.Exit(code=2)
        planned_acct_posts = len(handle_list) * posts_per_account
        est_cost = pricing.estimate_fetch(
            posts=planned_acct_posts * (2 if include_quoted else 1),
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

    with open_db(db) as database, XApiClient(settings.bearer_token, pricing=pricing) as client:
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
                    include_quoted=include_quoted,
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
            min_page_worst = pricing.estimate_fetch(
                posts=10 * (2 if include_quoted else 1),
                users=10,
            )
            cap_note = ""
            if res.budget_capped and res.pages_fetched == 0:
                cap_note = (
                    f" [yellow](stopped before page 1: min 10-post page worst-case "
                    f"costs ${min_page_worst:.2f})[/yellow]"
                )
            elif res.budget_capped:
                cap_note = " [yellow](stopped at budget cap)[/yellow]"

            console.print(
                f"[green]Fetched {total_linked} posts[/green] (new: {newly_inserted}, "
                f"users: {len(res.users)}) | Est. cost: [bold]${res.estimated_cost_usd:.3f}[/bold]"
                + cap_note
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
                min_acct_page = pricing.estimate_fetch(posts=5 * (2 if include_quoted else 1))
                if remaining_budget < min_acct_page:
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
                        include_quoted=include_quoted,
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
            scores = score_and_save(database, dataset_id, region=region_profile)
            outlier_cnt = sum(1 for s in scores if s.tier == "outlier")
            console.print(
                f"Scored {len(scores)} posts locally ($0) → "
                f"[bold green]{outlier_cnt} outliers[/bold green]."
            )
