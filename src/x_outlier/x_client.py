"""Official X API v2 client with strict pay-per-use budget guardrails.

Uses only official endpoints documented at https://docs.x.com/x-api/
and App-Only Bearer Token authentication (`X_BEARER_TOKEN`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from x_outlier import __version__
from x_outlier.config import PricingConfig
from x_outlier.db import utc_now_iso
from x_outlier.models import PostRecord, UserRecord

X_API_BASE_URL = "https://api.x.com/2"

TWEET_FIELDS = ",".join(
    [
        "id",
        "text",
        "author_id",
        "created_at",
        "lang",
        "public_metrics",
        "entities",
        "attachments",
        "referenced_tweets",
        "conversation_id",
        "note_tweet",
    ]
)

USER_FIELDS = ",".join(
    [
        "id",
        "username",
        "name",
        "location",
        "description",
        "public_metrics",
        "verified_type",
        "created_at",
    ]
)

MEDIA_FIELDS = "media_key,type,duration_ms"


class XApiError(RuntimeError):
    """Raised when the official X API returns an error response."""

    def __init__(self, status_code: int, message: str, payload: Any = None) -> None:
        super().__init__(f"X API error ({status_code}): {message}")
        self.status_code = status_code
        self.payload = payload


@dataclass
class FetchResult:
    posts: list[PostRecord] = field(default_factory=list)
    users: list[UserRecord] = field(default_factory=list)
    posts_billed: int = 0
    users_billed: int = 0
    counts_requests: int = 0
    estimated_cost_usd: float = 0.0
    budget_capped: bool = False
    pages_fetched: int = 0


def _infer_thread_roots(posts: list[PostRecord]) -> None:
    """Mark posts that have self-replies in the same conversation as thread roots."""
    by_id = {p.id: p for p in posts}
    for post in posts:
        if post.is_reply and post.conversation_id and post.conversation_id != post.id:
            root = by_id.get(post.conversation_id)
            if root is not None and root.author_id == post.author_id:
                root.is_thread_root = True


def parse_user(raw: dict[str, Any], *, fetched_at: str | None = None) -> UserRecord:
    metrics = raw.get("public_metrics") or {}
    return UserRecord(
        id=str(raw["id"]),
        username=str(raw.get("username", "")),
        name=str(raw.get("name", "")),
        location=str(raw.get("location", "") or ""),
        description=str(raw.get("description", "") or ""),
        followers_count=int(metrics.get("followers_count", 0) or 0),
        following_count=int(metrics.get("following_count", 0) or 0),
        tweet_count=int(metrics.get("tweet_count", 0) or 0),
        verified_type=str(raw.get("verified_type", "") or ""),
        created_at=str(raw.get("created_at", "") or ""),
        fetched_at=fetched_at or utc_now_iso(),
    )


def parse_post(
    raw: dict[str, Any],
    *,
    media_by_key: dict[str, dict[str, Any]] | None = None,
    tweets_by_id: dict[str, dict[str, Any]] | None = None,
    fetched_at: str | None = None,
) -> PostRecord:
    metrics = raw.get("public_metrics") or {}
    note_tweet = raw.get("note_tweet") or {}
    full_text = str(note_tweet.get("text") or raw.get("text") or "")

    refs = raw.get("referenced_tweets") or []
    ref_types = {str(r.get("type", "")) for r in refs}
    is_retweet = "retweeted" in ref_types
    is_quote = "quoted" in ref_types
    is_reply = "replied_to" in ref_types

    quoted_text = ""
    if is_quote and tweets_by_id:
        for ref in refs:
            if str(ref.get("type", "")) == "quoted":
                ref_raw = tweets_by_id.get(str(ref.get("id", "")))
                if ref_raw:
                    ref_note = ref_raw.get("note_tweet") or {}
                    quoted_text = str(ref_note.get("text") or ref_raw.get("text") or "").strip()
                break

    attachments = raw.get("attachments") or {}
    media_keys = attachments.get("media_keys") or []
    media_types: list[str] = []
    if media_keys and media_by_key:
        for mk in media_keys:
            m = media_by_key.get(mk)
            if m and m.get("type"):
                media_types.append(str(m["type"]))

    entities = raw.get("entities") or {}
    urls = entities.get("urls") or []
    # Filter out self-media t.co links and internal X/Twitter links (e.g. quote tweets).
    external_urls = [
        u
        for u in urls
        if not u.get("media_key")
        and not str(u.get("expanded_url", "")).lower().startswith(
            ("https://x.com/", "http://x.com/", "https://twitter.com/", "http://twitter.com/")
        )
    ]

    return PostRecord(
        id=str(raw["id"]),
        author_id=str(raw.get("author_id", "")),
        text=full_text,
        created_at=str(raw.get("created_at", "")),
        lang=str(raw.get("lang", "") or ""),
        conversation_id=str(raw.get("conversation_id", "") or ""),
        is_reply=is_reply,
        is_retweet=is_retweet,
        is_quote=is_quote,
        quoted_text=quoted_text,
        is_thread_root=False,
        has_media=bool(media_keys),
        media_types=media_types,
        has_url=bool(external_urls),
        like_count=int(metrics.get("like_count", 0) or 0),
        retweet_count=int(metrics.get("retweet_count", 0) or 0),
        reply_count=int(metrics.get("reply_count", 0) or 0),
        quote_count=int(metrics.get("quote_count", 0) or 0),
        bookmark_count=int(metrics.get("bookmark_count", 0) or 0),
        impression_count=int(metrics.get("impression_count", 0) or 0),
        raw_json=json.dumps(raw, ensure_ascii=False),
        fetched_at=fetched_at or utc_now_iso(),
    )


class XApiClient:
    """Official X API v2 client with cost accounting and rate-limit safety."""

    def __init__(
        self,
        bearer_token: str,
        *,
        pricing: PricingConfig | None = None,
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        sleep_on_rate_limit: bool = False,
        max_rate_limit_wait_seconds: int = 60,
    ) -> None:
        if not bearer_token or not bearer_token.strip():
            raise ValueError(
                "X_BEARER_TOKEN is required for official X API calls. "
                "Set it in .env or use `x-outlier demo` to test locally at $0."
            )
        self.bearer_token = bearer_token.strip()
        self.pricing = pricing or PricingConfig()
        self.max_retries = max_retries
        self.sleep_on_rate_limit = sleep_on_rate_limit
        self.max_rate_limit_wait_seconds = max_rate_limit_wait_seconds

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=X_API_BASE_URL,
            timeout=timeout_seconds,
            headers={
                "Authorization": f"Bearer {self.bearer_token}",
                "User-Agent": f"x-outlier-cli/{__version__} (official-x-api-v2)",
            },
        )

    def __enter__(self) -> XApiClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        attempt = 0

        while True:
            response = self._client.get(path, params=clean_params)

            if response.status_code == 200:
                return response.json()

            if response.status_code == 429:
                reset_hdr = response.headers.get("x-rate-limit-reset")
                wait_seconds = 15
                if reset_hdr and reset_hdr.isdigit():
                    wait_seconds = max(1, int(reset_hdr) - int(time.time()) + 1)
                if (
                    self.sleep_on_rate_limit
                    and attempt < self.max_retries
                    and wait_seconds <= self.max_rate_limit_wait_seconds
                ):
                    time.sleep(wait_seconds)
                    attempt += 1
                    continue
                raise XApiError(
                    429,
                    f"Rate limit exceeded. Retry after ~{wait_seconds}s.",
                    payload=self._safe_json(response),
                )

            if 500 <= response.status_code < 600 and attempt < self.max_retries:
                time.sleep(1.5 * (attempt + 1))
                attempt += 1
                continue

            payload = self._safe_json(response)
            detail = self._extract_error_message(payload, response.text)
            raise XApiError(response.status_code, detail, payload=payload)

    @staticmethod
    def _safe_json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except Exception:
            return None

    @staticmethod
    def _extract_error_message(payload: Any, fallback: str) -> str:
        if isinstance(payload, dict):
            if "detail" in payload:
                return str(payload["detail"])
            if "title" in payload:
                return str(payload["title"])
            if "errors" in payload and isinstance(payload["errors"], list) and payload["errors"]:
                first = payload["errors"][0]
                if isinstance(first, dict) and "message" in first:
                    return str(first["message"])
        return fallback[:300]

    # ---- Official Endpoints ----

    def count_recent(
        self,
        query: str,
        *,
        granularity: str = "day",
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict[str, Any]:
        """GET /2/tweets/counts/recent ($0.005 per request)."""
        return self._get(
            "/tweets/counts/recent",
            params={
                "query": query,
                "granularity": granularity,
                "start_time": start_time,
                "end_time": end_time,
            },
        )

    def lookup_users(self, usernames: list[str]) -> tuple[list[UserRecord], float]:
        """GET /2/users/by in batches of up to 100 usernames ($0.010 per user read)."""
        cleaned = [u.lstrip("@").strip() for u in usernames if u.strip()]
        if not cleaned:
            return [], 0.0

        users: list[UserRecord] = []
        now = utc_now_iso()
        for i in range(0, len(cleaned), 100):
            batch = cleaned[i : i + 100]
            payload = self._get(
                "/users/by",
                params={
                    "usernames": ",".join(batch),
                    "user.fields": USER_FIELDS,
                },
            )
            for raw_user in payload.get("data") or []:
                users.append(parse_user(raw_user, fetched_at=now))

        cost = self.pricing.estimate_fetch(users=len(users))
        return users, cost

    def search_recent(
        self,
        query: str,
        *,
        max_posts: int = 100,
        max_cost_usd: float = 1.0,
        sort_order: str = "relevancy",
        start_time: str | None = None,
        end_time: str | None = None,
        since_id: str | None = None,
        include_quoted: bool = False,
    ) -> FetchResult:
        """GET /2/tweets/search/recent with strict per-page cost guardrails."""
        result = FetchResult()
        seen_post_ids: set[str] = set()
        seen_billed_post_ids: set[str] = set()
        seen_user_ids: dict[str, UserRecord] = {}
        next_token: str | None = None
        expansions = (
            "author_id,attachments.media_keys,referenced_tweets.id"
            if include_quoted
            else "author_id,attachments.media_keys"
        )
        worst_case_unit_cost = (
            self.pricing.post_read * (2 if include_quoted else 1) + self.pricing.user_read
        )

        while len(result.posts) < max_posts:
            remaining_posts = max_posts - len(result.posts)
            # X API requires max_results in [10, 100] for /tweets/search/recent.
            page_size = max(10, min(100, remaining_posts))

            # Budget check before issuing request (conservative: assume up to page_size new users
            # and, when include_quoted=True, up to page_size referenced quoted posts).
            remaining_budget = max_cost_usd - result.estimated_cost_usd
            worst_case_page_cost = page_size * worst_case_unit_cost
            if remaining_budget + 1e-9 < worst_case_page_cost:
                # Shrink page_size if budget can still safely cover >= 10 posts + expansions.
                affordable_posts = (
                    int((remaining_budget + 1e-9) // worst_case_unit_cost)
                    if worst_case_unit_cost > 0
                    else page_size
                )
                if affordable_posts < 10:
                    result.budget_capped = True
                    break
                page_size = min(page_size, affordable_posts)

            payload = self._get(
                "/tweets/search/recent",
                params={
                    "query": query,
                    "max_results": page_size,
                    "sort_order": sort_order,
                    "start_time": start_time,
                    "end_time": end_time,
                    "since_id": since_id,
                    "next_token": next_token,
                    "tweet.fields": TWEET_FIELDS,
                    "expansions": expansions,
                    "user.fields": USER_FIELDS,
                    "media.fields": MEDIA_FIELDS,
                },
            )
            result.pages_fetched += 1

            now = utc_now_iso()
            includes = payload.get("includes") or {}
            media_by_key = {
                str(m["media_key"]): m for m in (includes.get("media") or []) if m.get("media_key")
            }
            tweets_by_id = {
                str(t["id"]): t for t in (includes.get("tweets") or []) if t.get("id")
            }

            new_users_on_page = 0
            for raw_user in includes.get("users") or []:
                u = parse_user(raw_user, fetched_at=now)
                if u.id not in seen_user_ids:
                    seen_user_ids[u.id] = u
                    new_users_on_page += 1

            raw_posts = payload.get("data") or []
            new_billed_posts_on_page = 0
            for raw_post in raw_posts:
                p = parse_post(
                    raw_post,
                    media_by_key=media_by_key,
                    tweets_by_id=tweets_by_id if include_quoted else None,
                    fetched_at=now,
                )
                if p.id not in seen_post_ids:
                    seen_post_ids.add(p.id)
                    result.posts.append(p)
                if p.id not in seen_billed_post_ids:
                    seen_billed_post_ids.add(p.id)
                    new_billed_posts_on_page += 1

            if include_quoted:
                for inc_id in tweets_by_id:
                    if inc_id not in seen_billed_post_ids:
                        seen_billed_post_ids.add(inc_id)
                        new_billed_posts_on_page += 1

            # X deduplicates resources within a 24h UTC window.
            result.posts_billed += new_billed_posts_on_page
            result.users_billed += new_users_on_page
            result.estimated_cost_usd = self.pricing.estimate_fetch(
                posts=result.posts_billed,
                users=result.users_billed,
            )

            meta = payload.get("meta") or {}
            next_token = meta.get("next_token")
            if not next_token or not raw_posts:
                break

            if result.estimated_cost_usd >= max_cost_usd:
                result.budget_capped = True
                break

        _infer_thread_roots(result.posts)
        result.users = list(seen_user_ids.values())
        return result

    def fetch_user_tweets(
        self,
        user: UserRecord,
        *,
        max_posts: int = 50,
        max_cost_usd: float = 1.0,
        exclude: str = "retweets,replies",
        since_id: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        include_quoted: bool = False,
    ) -> FetchResult:
        """GET /2/users/{id}/tweets with strict per-page cost guardrails."""
        result = FetchResult()
        seen_post_ids: set[str] = set()
        seen_billed_post_ids: set[str] = set()
        next_token: str | None = None
        expansions = (
            "attachments.media_keys,referenced_tweets.id"
            if include_quoted
            else "attachments.media_keys"
        )
        worst_case_unit_cost = self.pricing.post_read * (2 if include_quoted else 1)

        while len(result.posts) < max_posts:
            remaining_posts = max_posts - len(result.posts)
            # X API requires max_results in [5, 100] for /users/{id}/tweets.
            page_size = max(5, min(100, remaining_posts))

            remaining_budget = max_cost_usd - result.estimated_cost_usd
            affordable_posts = (
                int((remaining_budget + 1e-9) // worst_case_unit_cost)
                if worst_case_unit_cost > 0
                else page_size
            )
            if affordable_posts < 5:
                result.budget_capped = True
                break
            page_size = min(page_size, affordable_posts)

            payload = self._get(
                f"/users/{user.id}/tweets",
                params={
                    "max_results": page_size,
                    "exclude": exclude or None,
                    "since_id": since_id,
                    "start_time": start_time,
                    "end_time": end_time,
                    "pagination_token": next_token,
                    "tweet.fields": TWEET_FIELDS,
                    "expansions": expansions,
                    "media.fields": MEDIA_FIELDS,
                },
            )
            result.pages_fetched += 1

            now = utc_now_iso()
            includes = payload.get("includes") or {}
            media_by_key = {
                str(m["media_key"]): m for m in (includes.get("media") or []) if m.get("media_key")
            }
            tweets_by_id = {
                str(t["id"]): t for t in (includes.get("tweets") or []) if t.get("id")
            }

            raw_posts = payload.get("data") or []
            new_billed_posts_on_page = 0
            for raw_post in raw_posts:
                raw_post.setdefault("author_id", user.id)
                p = parse_post(
                    raw_post,
                    media_by_key=media_by_key,
                    tweets_by_id=tweets_by_id if include_quoted else None,
                    fetched_at=now,
                )
                if p.id not in seen_post_ids:
                    seen_post_ids.add(p.id)
                    result.posts.append(p)
                if p.id not in seen_billed_post_ids:
                    seen_billed_post_ids.add(p.id)
                    new_billed_posts_on_page += 1

            if include_quoted:
                for inc_id in tweets_by_id:
                    if inc_id not in seen_billed_post_ids:
                        seen_billed_post_ids.add(inc_id)
                        new_billed_posts_on_page += 1

            result.posts_billed += new_billed_posts_on_page
            result.estimated_cost_usd = self.pricing.estimate_fetch(posts=result.posts_billed)

            meta = payload.get("meta") or {}
            next_token = meta.get("next_token")
            if not next_token or not raw_posts:
                break

            if result.estimated_cost_usd >= max_cost_usd:
                result.budget_capped = True
                break

        _infer_thread_roots(result.posts)
        result.users = [user]
        return result

    def get_usage(self, *, days: int = 7) -> dict[str, Any]:
        """GET /2/usage/tweets — official X API usage report."""
        days_clamped = max(1, min(90, days))
        return self._get("/usage/tweets", params={"days": days_clamped})
