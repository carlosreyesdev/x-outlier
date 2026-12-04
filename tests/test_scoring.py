"""Tests for normalized outlier scoring and comparative structural lifts."""

from __future__ import annotations

from x_outlier.demo import build_demo_data
from x_outlier.models import PostWithAuthor, ScoredPost
from x_outlier.regions import get_region
from x_outlier.scoring import compute_comparative_stats, score_dataset


def test_big_account_mediocre_posts_are_not_false_outliers() -> None:
    users, posts = build_demo_data(lang="es")
    user_map = {u.id: u for u in users}
    items = [PostWithAuthor(post=p, author=user_map[p.author_id]) for p in posts]

    scores = score_dataset(1, items, region=get_region("latam"))
    by_id = {s.post_id: s for s in scores}

    # Big account (145k followers, ~300 likes) must NOT score as outlier.
    for big_pid in ("10028", "10029", "10030", "10031", "10032"):
        assert by_id[big_pid].tier != "outlier", f"Big account post {big_pid} falsely outlier!"

    # Small/mid account breakout posts MUST score as outliers.
    for viral_pid in ("10001", "10002", "10003", "10004", "10005", "10006", "10007", "10008"):
        assert by_id[viral_pid].tier == "outlier", f"Expected {viral_pid} to be outlier!"
        assert by_id[viral_pid].outlier_score >= 2.2


def test_comparative_stats_detects_real_structural_lifts() -> None:
    users, posts = build_demo_data(lang="es")
    user_map = {u.id: u for u in users}
    items = [PostWithAuthor(post=p, author=user_map[p.author_id]) for p in posts]
    post_map = {p.id: p for p in posts}

    scores = score_dataset(1, items, region=get_region("latam"))
    scored_posts = [
        ScoredPost(
            post=post_map[s.post_id], author=user_map[post_map[s.post_id].author_id], score=s
        )
        for s in scores
    ]

    stats = compute_comparative_stats(scored_posts)
    lifts = {t["key"]: t for t in stats["trait_lifts"]}

    assert stats["tier_counts"]["outlier"] >= 6
    assert lifts["has_list_structure"]["delta_pp"] > 30.0
    assert lifts["has_numbers"]["delta_pp"] > 30.0
    assert lifts["has_url"]["delta_pp"] < 0.0  # Link dumps underperform in demo set


def test_region_matching_uses_word_boundaries() -> None:
    users, posts = build_demo_data(lang="es")
    user_map = {u.id: u for u in users}
    items = [PostWithAuthor(post=p, author=user_map[p.author_id]) for p in posts]

    scores = score_dataset(1, items, region=get_region("mx"))
    by_id = {s.post_id: s for s in scores}

    # sofia_builders (CDMX, México) & diego_systems (Monterrey, MX) match profile_location.
    assert by_id["10001"].features.region_match == "profile_location"
    assert by_id["10003"].features.region_match == "profile_location"
    # mega_tech_news (Madrid, España) is lang_only for `mx`.
    assert by_id["10028"].features.region_match == "lang_only"


def test_score_empty_dataset() -> None:
    assert score_dataset(1, []) == []
