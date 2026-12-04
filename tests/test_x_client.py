"""Tests for official X API v2 client using mocked HTTP responses (respx)."""

from __future__ import annotations

import httpx
import pytest
import respx

from x_outlier.config import PricingConfig
from x_outlier.models import UserRecord
from x_outlier.x_client import X_API_BASE_URL, XApiClient, XApiError


@respx.mock
def test_search_recent_handles_note_tweet_pagination_and_budget_cap() -> None:
    page1 = {
        "data": [
            {
                "id": "101",
                "author_id": "u1",
                "text": "Short preview...",
                "note_tweet": {"text": "Full long-form post text without truncation."},
                "created_at": "2026-06-01T15:00:00Z",
                "lang": "es",
                "conversation_id": "101",
                "public_metrics": {
                    "like_count": 120,
                    "retweet_count": 20,
                    "reply_count": 10,
                    "quote_count": 5,
                    "bookmark_count": 80,
                    "impression_count": 9000,
                },
                "attachments": {"media_keys": ["m1"]},
            }
        ],
        "includes": {
            "users": [
                {
                    "id": "u1",
                    "username": "alice",
                    "name": "Alice",
                    "location": "CDMX",
                    "description": "Builder",
                    "public_metrics": {"followers_count": 2500},
                }
            ],
            "media": [{"media_key": "m1", "type": "photo"}],
        },
        "meta": {"next_token": "tok_page_2", "result_count": 1},
    }

    route = respx.get(f"{X_API_BASE_URL}/tweets/search/recent").mock(
        return_value=httpx.Response(200, json=page1)
    )

    # Budget $0.15 covers the worst-case minimum 10-post page (10 posts + 10 authors = $0.15).
    # After billing 1 post + 1 user ($0.015), remaining budget ($0.135) cannot safely cover
    # another 10-post worst-case page ($0.15), so pagination caps safely after page 1.
    with XApiClient("test-token", pricing=PricingConfig()) as client:
        res = client.search_recent(
            "agentes IA",
            max_posts=50,
            max_cost_usd=0.15,
        )

    assert route.call_count == 1
    assert route.calls[0].request.url.params["max_results"] == "10"
    assert res.budget_capped is True
    assert len(res.posts) == 1
    assert res.posts[0].text == "Full long-form post text without truncation."
    assert res.posts[0].has_media is True
    assert res.posts[0].media_types == ["photo"]
    assert res.posts[0].bookmark_count == 80
    assert res.estimated_cost_usd == 0.015  # 1 post ($0.005) + 1 user ($0.010)


@respx.mock
def test_search_recent_enforces_worst_case_user_plus_post_budget() -> None:
    route = respx.get(f"{X_API_BASE_URL}/tweets/search/recent").mock(
        return_value=httpx.Response(200, json={"data": [], "includes": {}, "meta": {}})
    )

    with XApiClient("test-token", pricing=PricingConfig()) as client:
        # $0.10 < $0.15 minimum worst-case 10-post page -> must refuse to issue any request.
        blocked = client.search_recent("agentes IA", max_posts=50, max_cost_usd=0.10)
        assert blocked.budget_capped is True
        assert blocked.pages_fetched == 0
        assert route.call_count == 0

        # $0.50 with max_posts=100 -> must shrink max_results to 33 (33 * $0.015 = $0.495 <= $0.50).
        client.search_recent("agentes IA", max_posts=100, max_cost_usd=0.50)
        assert route.call_count == 1
        assert route.calls[0].request.url.params["max_results"] == "33"


@respx.mock
def test_fetch_user_tweets_with_include_quoted_expands_and_bills_quoted_posts() -> None:
    route = respx.get(f"{X_API_BASE_URL}/users/u42/tweets").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "701",
                        "text": "Lo estoy usando y es brutal! https://t.co/abc",
                        "created_at": "2026-06-02T14:00:00Z",
                        "lang": "es",
                        "referenced_tweets": [{"type": "quoted", "id": "999"}],
                        "entities": {
                            "urls": [
                                {
                                    "url": "https://t.co/abc",
                                    "expanded_url": "https://twitter.com/other/status/999",
                                }
                            ]
                        },
                        "public_metrics": {"like_count": 300, "bookmark_count": 150},
                    }
                ],
                "includes": {
                    "tweets": [
                        {
                            "id": "999",
                            "text": "We just launched our new open-source local runner.",
                        }
                    ]
                },
                "meta": {"result_count": 1},
            },
        )
    )

    user = UserRecord(id="u42", username="builder_es")
    with XApiClient("test-token", pricing=PricingConfig()) as client:
        res = client.fetch_user_tweets(
            user,
            max_posts=10,
            max_cost_usd=0.10,
            include_quoted=True,
        )

    assert route.call_count == 1
    assert "referenced_tweets.id" in route.calls[0].request.url.params["expansions"]
    # Budget $0.10 with include_quoted worst-case ($0.010/post) caps max_results to 10.
    assert route.calls[0].request.url.params["max_results"] == "10"
    assert len(res.posts) == 1
    assert res.posts[0].is_quote is True
    assert res.posts[0].has_url is False
    assert res.posts[0].quoted_text == "We just launched our new open-source local runner."
    # 1 primary post + 1 included quoted post = 2 billed posts ($0.010).
    assert res.posts_billed == 2
    assert res.estimated_cost_usd == 0.010


@respx.mock
def test_lookup_users_and_fetch_user_tweets() -> None:
    respx.get(f"{X_API_BASE_URL}/users/by").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "u42",
                        "username": "builder_mx",
                        "name": "Builder MX",
                        "location": "Monterrey, MX",
                        "public_metrics": {"followers_count": 4200},
                    }
                ]
            },
        )
    )

    respx.get(f"{X_API_BASE_URL}/users/u42/tweets").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "501",
                        "text": "Post uno",
                        "created_at": "2026-06-02T14:00:00Z",
                        "lang": "es",
                        "public_metrics": {"like_count": 50, "bookmark_count": 20},
                    },
                    {
                        "id": "502",
                        "text": "Post dos",
                        "created_at": "2026-06-01T14:00:00Z",
                        "lang": "es",
                        "public_metrics": {"like_count": 10, "bookmark_count": 1},
                    },
                ],
                "meta": {"result_count": 2},
            },
        )
    )

    with XApiClient("test-token", pricing=PricingConfig()) as client:
        users, lookup_cost = client.lookup_users(["@builder_mx"])
        assert len(users) == 1
        assert lookup_cost == 0.010
        assert users[0].followers_count == 4200

        res = client.fetch_user_tweets(users[0], max_posts=10, max_cost_usd=0.50)
        assert len(res.posts) == 2
        assert res.estimated_cost_usd == 0.010
        assert res.budget_capped is False


@respx.mock
def test_count_recent_and_usage_and_429() -> None:
    respx.get(f"{X_API_BASE_URL}/tweets/counts/recent").mock(
        return_value=httpx.Response(
            200,
            json={"data": [], "meta": {"total_tweet_count": 432}},
        )
    )
    respx.get(f"{X_API_BASE_URL}/usage/tweets").mock(
        return_value=httpx.Response(
            200,
            json={"data": {"project_usage": "120"}},
        )
    )
    respx.get(f"{X_API_BASE_URL}/users/u99/tweets").mock(
        return_value=httpx.Response(
            429,
            json={"title": "Too Many Requests"},
            headers={"x-rate-limit-reset": "9999999999"},
        )
    )

    with XApiClient("test-token", sleep_on_rate_limit=False) as client:
        counts = client.count_recent("sqlite")
        assert counts["meta"]["total_tweet_count"] == 432

        usage = client.get_usage(days=7)
        assert usage["data"]["project_usage"] == "120"

        with pytest.raises(XApiError) as exc_info:
            client.fetch_user_tweets(
                UserRecord(id="u99", username="rate_limited"),
                max_posts=10,
                max_cost_usd=0.50,
            )
        assert exc_info.value.status_code == 429
