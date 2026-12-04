"""Tests for normalized outlier scoring and comparative structural lifts."""

from __future__ import annotations

from x_outlier.demo import build_demo_data
from x_outlier.models import PostRecord, PostWithAuthor, ScoredPost, UserRecord
from x_outlier.regions import classify_region_match, get_region
from x_outlier.scoring import (
    benjamini_hochberg_adjust,
    compute_comparative_stats,
    extract_features,
    score_dataset,
)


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


def test_benjamini_hochberg_fdr_adjusts_multiple_tests() -> None:
    # 1 strong signal + 19 noisy/marginal tests: p=0.04 should be demoted above 0.20 FDR.
    p_vals = [0.0001, 0.04] + [0.8] * 18
    q_vals = benjamini_hochberg_adjust(p_vals)
    assert q_vals[0] == 0.002  # 0.0001 * 20 / 1
    assert q_vals[1] == 0.4  # 0.04 * 20 / 2 -> demoted out of high/medium confidence
    assert all(0.0 <= q <= 1.0 for q in q_vals)
    assert benjamini_hochberg_adjust([]) == []


def test_personal_hook_heuristic_avoids_generic_time_false_positives() -> None:
    author = UserRecord(id="u1", username="tester", followers_count=1_000)

    for generic_text in (
        "Hoy hace calor en la ciudad.",
        "Ayer anunciaron una actualización de la API.",
        "After the release, adoption grew quickly.",
    ):
        feats = extract_features(
            PostWithAuthor(
                post=PostRecord(
                    id="p1",
                    author_id="u1",
                    text=generic_text,
                    created_at="2026-06-01T15:00:00Z",
                ),
                author=author,
            )
        )
        assert feats.hook_has_personal_cue is False, f"False positive on: {generic_text}"

    for personal_text in (
        "Hoy migré mi caché a SQLite y bajó 10x.",
        "I analyzed 500 posts and found 3 patterns.",
        "Probé publicar a 4 horarios distintos.",
    ):
        feats = extract_features(
            PostWithAuthor(
                post=PostRecord(
                    id="p2",
                    author_id="u1",
                    text=personal_text,
                    created_at="2026-06-01T15:00:00Z",
                ),
                author=author,
            )
        )
        assert feats.hook_has_personal_cue is True, f"Missed personal hook on: {personal_text}"


def test_valencia_region_disambiguation_between_ve_and_es() -> None:
    ve = get_region("ve")
    es = get_region("es")

    assert (
        classify_region_match(
            region=ve,
            post_lang="es",
            author_username="u1",
            author_location="Valencia, Carabobo",
            author_description="",
        )
        == "profile_location"
    )
    assert (
        classify_region_match(
            region=es,
            post_lang="es",
            author_username="u1",
            author_location="Valencia, Carabobo",
            author_description="",
        )
        == "lang_only"
    )
    assert (
        classify_region_match(
            region=es,
            post_lang="es",
            author_username="u2",
            author_location="Valencia, España",
            author_description="",
        )
        == "profile_location"
    )
    assert (
        classify_region_match(
            region=ve,
            post_lang="es",
            author_username="u2",
            author_location="Valencia, España",
            author_description="",
        )
        == "lang_only"
    )
    # Ambiguous bare "Valencia" should not claim either country as profile_location.
    assert (
        classify_region_match(
            region=ve,
            post_lang="es",
            author_username="u3",
            author_location="Valencia",
            author_description="",
        )
        == "lang_only"
    )
    assert (
        classify_region_match(
            region=es,
            post_lang="es",
            author_username="u3",
            author_location="Valencia",
            author_description="",
        )
        == "lang_only"
    )


def test_tco_media_and_quote_links_do_not_falsely_trigger_has_url() -> None:
    author = UserRecord(id="u1", username="dev", followers_count=5_000)

    # X API media/quote posts carry t.co links in text even when entities had no external URL.
    media_post = PostRecord(
        id="m1",
        author_id="u1",
        text="A claude code se le coló un mensaje. https://t.co/iGxfbIX0eJ",
        created_at="2026-06-01T15:00:00Z",
        has_media=True,
        has_url=False,
    )
    assert extract_features(PostWithAuthor(post=media_post, author=author)).has_url is False

    # When X API entities confirmed an external URL, has_url=True is preserved.
    ext_x_post = PostRecord(
        id="m2",
        author_id="u1",
        text="Nueva herramienta: https://t.co/lxlANp0GaC https://t.co/8dWKHVtNDi",
        created_at="2026-06-01T15:00:00Z",
        has_media=True,
        has_url=True,
    )
    assert extract_features(PostWithAuthor(post=ext_x_post, author=author)).has_url is True

    # Non-t.co external URLs in raw text still trigger has_url=True.
    raw_ext = PostRecord(
        id="m3",
        author_id="u1",
        text="Repo en https://github.com/example/project",
        created_at="2026-06-01T15:00:00Z",
        has_url=False,
    )
    assert extract_features(PostWithAuthor(post=raw_ext, author=author)).has_url is True


def test_checkmark_and_emoji_lists_detected_as_list_structure() -> None:
    author = UserRecord(id="u1", username="dev", followers_count=5_000)
    text = (
        "Publicar apps es un lío. Esta herramienta te ayuda.\n\n"
        "✓ Revisa +120 normas\n"
        "✓ Se ejecuta en tu ordenador\n"
        "✅ Cumple ley de IA europea"
    )
    post = PostRecord(
        id="c1",
        author_id="u1",
        text=text,
        created_at="2026-06-01T15:00:00Z",
    )
    assert extract_features(PostWithAuthor(post=post, author=author)).has_list_structure is True


def test_constant_traits_excluded_from_bh_fdr_denominator() -> None:
    # Build minimal synthetic scored set where only `has_list_structure` varies cleanly
    # and many traits are constant (0% vs 0% or 100% vs 100%).
    author = UserRecord(
        id="u1",
        username="dev",
        followers_count=5_000,
        verified_type="blue",
    )
    items: list[PostWithAuthor] = []
    for i in range(6):
        items.append(
            PostWithAuthor(
                post=PostRecord(
                    id=f"out_{i}",
                    author_id="u1",
                    text="Resumen clave\n✓ Punto uno\n✓ Punto dos",
                    created_at="2026-06-01T15:00:00Z",
                    like_count=400,
                    bookmark_count=300,
                    retweet_count=60,
                ),
                author=author,
            )
        )
    for i in range(10):
        items.append(
            PostWithAuthor(
                post=PostRecord(
                    id=f"base_{i}",
                    author_id="u1",
                    text="Nota breve de martes sin estructura.",
                    created_at="2026-06-01T15:00:00Z",
                    like_count=20,
                    bookmark_count=2,
                    retweet_count=1,
                ),
                author=author,
            )
        )

    scores = score_dataset(1, items)
    by_id = {it.post.id: it for it in items}
    scored = [
        ScoredPost(post=by_id[s.post_id].post, author=by_id[s.post_id].author, score=s)
        for s in scores
    ]
    stats = compute_comparative_stats(scored)
    lifts = {t["key"]: t for t in stats["trait_lifts"]}

    # Constant 100% vs 100% and 0% vs 0% traits keep q=1.0 and do not inflate the single
    # varying trait (`has_list_structure`), so q_value == p_value when m_testable == 1.
    assert lifts["author_verified"]["q_value"] == 1.0
    assert lifts["has_hashtags"]["q_value"] == 1.0
    assert lifts["has_list_structure"]["q_value"] == lifts["has_list_structure"]["p_value"]
    assert lifts["has_list_structure"]["confidence"] == "high"
