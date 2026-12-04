"""Adversarial benchmark and statistical rigor tests for the upgraded scoring engine."""

from __future__ import annotations

import math
import random
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from x_outlier.db import OUTLIER_DB_APPLICATION_ID, OutlierDB
from x_outlier.models import PostRecord, PostWithAuthor, ScoredPost, UserRecord
from x_outlier.report import _select_samples
from x_outlier.scoring import (
    _fit_power_law,
    compute_comparative_stats,
    extract_features,
    fisher_exact_two_sided,
    score_dataset,
)
from x_outlier.x_client import _infer_thread_roots

_NOW = datetime(2026, 12, 3, 18, 0, 0, tzinfo=UTC)
_NOW_ISO = _NOW.isoformat(timespec="seconds")


def _iso_hours_ago(hours: float) -> str:
    return (_NOW - timedelta(hours=hours)).isoformat(timespec="seconds").replace("+00:00", "Z")


def _make_user(uid: str, followers: int, *, verified_type: str = "") -> UserRecord:
    return UserRecord(
        id=uid,
        username=f"user_{uid}",
        followers_count=followers,
        verified_type=verified_type,
        fetched_at=_NOW_ISO,
    )


def _make_post(
    pid: str,
    author_id: str,
    text: str,
    *,
    likes: int = 20,
    replies: int = 2,
    retweets: int = 2,
    quotes: int = 0,
    bookmarks: int = 4,
    impressions: int = 0,
    hours_ago: float = 48.0,
    is_reply: bool = False,
    conversation_id: str = "",
) -> PostRecord:
    return PostRecord(
        id=pid,
        author_id=author_id,
        text=text,
        created_at=_iso_hours_ago(hours_ago),
        fetched_at=_NOW_ISO,
        lang="es",
        conversation_id=conversation_id or pid,
        is_reply=is_reply,
        like_count=likes,
        reply_count=replies,
        retweet_count=retweets,
        quote_count=quotes,
        bookmark_count=bookmarks,
        impression_count=impressions,
    )


def test_feature_extraction_fixes_url_question_and_word_boundaries() -> None:
    user = _make_user("u1", 5_000)

    # URL with ?utm_source=x must NOT trigger question features.
    p_url = _make_post(
        "p_url",
        "u1",
        "Nuevo lanzamiento en https://example.com/app?utm_source=x&ref=home\n"
        "Les transmito un comentario breve sobre el vómito técnico.",
    )
    feats = extract_features(PostWithAuthor(post=p_url, author=user))
    assert feats.has_url is True
    assert feats.hook_starts_with_question is False
    assert feats.has_question is False
    # Substring false positives fixed via word boundaries:
    # 'transmito'/'vómito' != 'mito'; 'comentario' != 'comenta'.
    assert feats.hook_has_contrarian_cue is False
    assert feats.has_cta is False

    # Genuine word-boundary matches still trigger cleanly.
    p_real = _make_post(
        "p_real",
        "u1",
        "El mito más caro sobre SQLite 1/5\n\nComenta qué arquitectura usas #sqlite @alice_dev",
    )
    feats_real = extract_features(PostWithAuthor(post=p_real, author=user))
    assert feats_real.hook_has_contrarian_cue is True
    assert feats_real.has_cta is True
    assert feats_real.is_thread_root is True
    assert feats_real.has_hashtags is True
    assert feats_real.hashtag_count == 1
    assert feats_real.has_mentions is True
    assert feats_real.mention_count == 1


def test_infer_thread_roots_from_conversation_self_replies() -> None:
    root = _make_post("100", "u1", "Inicio de análisis técnico", conversation_id="100")
    reply_self = _make_post(
        "101", "u1", "Segundo punto del hilo", is_reply=True, conversation_id="100"
    )
    reply_other = _make_post(
        "102", "u2", "Buen aporte", is_reply=True, conversation_id="100"
    )
    standalone = _make_post("200", "u1", "Post suelto", conversation_id="200")

    _infer_thread_roots([root, reply_self, reply_other, standalone])
    assert root.is_thread_root is True
    assert standalone.is_thread_root is False


def test_power_law_fairness_recovers_slope_and_catches_mega_account_hit() -> None:
    """Power-law scaling must not crush genuine 200k mega-account outliers."""
    rng = random.Random(42)
    follower_tiers = [400, 1_200, 4_500, 15_000, 60_000, 220_000]
    items: list[PostWithAuthor] = []
    pid = 1

    # Generate realistic E ~ 0.15 * F^0.72 baseline across all 6 tiers.
    for tier_idx, followers in enumerate(follower_tiers):
        for a_idx in range(2):
            uid = f"u_{tier_idx}_{a_idx}"
            user = _make_user(uid, followers)
            base_likes = 0.15 * (followers**0.72)
            for _ in range(5):
                noise = math.exp(rng.gauss(0.0, 0.22))
                likes = max(1, int(round(base_likes * noise)))
                bookmarks = max(0, int(round(likes * 0.18)))
                post = _make_post(
                    str(pid),
                    uid,
                    "Post normal de seguimiento diario sobre software.",
                    likes=likes,
                    replies=max(0, likes // 12),
                    retweets=max(0, likes // 10),
                    bookmarks=bookmarks,
                    impressions=max(200, likes * 50),
                )
                items.append(PostWithAuthor(post=post, author=user))
                pid += 1

    # Inject a genuine 6x breakout on the 220k mega-account!
    mega_user = _make_user("u_5_0", 220_000)
    mega_base_likes = 0.15 * (220_000**0.72)  # ~1060 likes
    mega_hit = _make_post(
        "mega_hit",
        "u_5_0",
        "La mayoría escala mal SQLite: 3 reglas que nos ahorraron $40,000 al año.",
        likes=int(mega_base_likes * 6.0),
        replies=380,
        retweets=1_100,
        quotes=220,
        bookmarks=int(mega_base_likes * 4.5),
        impressions=int(mega_base_likes * 6.0 * 35),
    )
    items.append(PostWithAuthor(post=mega_hit, author=mega_user))

    # Verify Theil-Sen slope recovery is close to true 0.72.
    obs = [
        (
            math.log(max(it.author.followers_count, 250)),
            math.log(it.post.like_count + 1),
            it.author.id,
        )
        for it in items
    ]
    _, fitted_slope = _fit_power_law(obs)
    assert 0.58 <= fitted_slope <= 0.85

    scores = score_dataset(1, items)
    by_id = {s.post_id: s for s in scores}
    assert by_id["mega_hit"].tier == "outlier"
    assert by_id["mega_hit"].outlier_score >= 4.0


def test_rage_bait_and_engagement_bait_are_demoted() -> None:
    user = _make_user("u1", 8_000)
    items: list[PostWithAuthor] = []
    for i in range(8):
        items.append(
            PostWithAuthor(
                post=_make_post(
                    f"base_{i}",
                    "u1",
                    f"Nota normal número {i}",
                    likes=40,
                    replies=4,
                    retweets=3,
                    bookmarks=6,
                    impressions=2_500,
                ),
                author=user,
            )
        )

    # Classic ratioed rage-bait: 45 likes, 380 angry replies, 140 dunk quotes, 2 bookmarks.
    rage = _make_post(
        "rage_bait",
        "u1",
        "Opinión absurda diseñada solo para pelear.",
        likes=45,
        replies=380,
        retweets=12,
        quotes=140,
        bookmarks=2,
        impressions=85_000,
    )
    # Engagement-farming giveaway / DM bait.
    giveaway = _make_post(
        "dm_bait",
        "u1",
        "Comment 'AGENT' and RT + follow and I'll DM you my 50 prompts!",
        likes=380,
        replies=420,
        retweets=290,
        quotes=10,
        bookmarks=160,
        impressions=40_000,
    )
    # Genuine saveable outlier.
    genuine = _make_post(
        "genuine_hit",
        "u1",
        "Después de 90 días usando SQLite en producción, 3 lecciones concretas:\n"
        "1. WAL\n2. Backups\n3. Índices",
        likes=420,
        replies=38,
        retweets=85,
        quotes=22,
        bookmarks=340,
        impressions=18_000,
    )

    items.extend(
        [
            PostWithAuthor(post=rage, author=user),
            PostWithAuthor(post=giveaway, author=user),
            PostWithAuthor(post=genuine, author=user),
        ]
    )

    scores = score_dataset(1, items)
    by_id = {s.post_id: s for s in scores}

    assert by_id["rage_bait"].features.is_ratioed is True
    assert by_id["rage_bait"].archetype == "controversy"
    assert by_id["rage_bait"].tier != "outlier"

    assert by_id["dm_bait"].features.is_engagement_bait is True
    assert by_id["dm_bait"].tier != "outlier"

    assert by_id["genuine_hit"].tier == "outlier"
    assert by_id["genuine_hit"].archetype == "saveable"
    assert by_id["genuine_hit"].outlier_score > by_id["rage_bait"].outlier_score
    assert by_id["genuine_hit"].outlier_score > by_id["dm_bait"].outlier_score


def test_age_maturity_and_impressions_resonance() -> None:
    user = _make_user("u1", 10_000)
    items = [
        PostWithAuthor(
            post=_make_post(
                f"b_{i}",
                "u1",
                f"Actualización rutinaria {i}",
                likes=50,
                replies=5,
                retweets=4,
                bookmarks=8,
                impressions=3_000,
                hours_ago=48.0,
            ),
            author=user,
        )
        for i in range(8)
    ]

    # Same engagement, 3h old vs 72h old -> fresher post has higher velocity/score.
    fresh_3h = _make_post(
        "fresh_3h",
        "u1",
        "3 métricas concretas que cambiaron nuestra retención.",
        likes=140,
        replies=14,
        retweets=20,
        bookmarks=75,
        impressions=5_000,
        hours_ago=3.0,
    )
    old_72h = _make_post(
        "old_72h",
        "u1",
        "3 métricas concretas que cambiaron nuestra retención.",
        likes=140,
        replies=14,
        retweets=20,
        bookmarks=75,
        impressions=5_000,
        hours_ago=72.0,
    )
    # Immature 15-minute post with tiny counts must NOT explode into an outlier.
    baby_post = _make_post(
        "baby_15m",
        "u1",
        "Recién publicado hace 15 minutos.",
        likes=4,
        replies=0,
        retweets=0,
        bookmarks=1,
        impressions=180,
        hours_ago=0.25,
    )
    # Hollow-reach vs high-resonance (same raw likes/bookmarks, wildly different impressions).
    hollow_reach = _make_post(
        "hollow_reach",
        "u1",
        "Post empujado por RT ajeno con poca conversión.",
        likes=150,
        replies=8,
        retweets=15,
        bookmarks=20,
        impressions=350_000,
        hours_ago=48.0,
    )
    high_resonance = _make_post(
        "high_resonance",
        "u1",
        "Post compacto con altísima densidad de guardados.",
        likes=150,
        replies=8,
        retweets=15,
        bookmarks=20,
        impressions=2_500,
        hours_ago=48.0,
    )

    for p in (fresh_3h, old_72h, baby_post, hollow_reach, high_resonance):
        items.append(PostWithAuthor(post=p, author=user))

    scores = score_dataset(1, items)
    by_id = {s.post_id: s for s in scores}

    assert by_id["fresh_3h"].maturity_factor < 0.65
    assert by_id["old_72h"].maturity_factor == 1.0
    assert by_id["fresh_3h"].outlier_score > by_id["old_72h"].outlier_score

    assert by_id["baby_15m"].features.is_immature is True
    assert by_id["baby_15m"].tier != "outlier"

    assert by_id["high_resonance"].impression_conversion_ratio is not None
    assert by_id["hollow_reach"].impression_conversion_ratio is not None
    assert (
        by_id["high_resonance"].impression_conversion_ratio
        > by_id["hollow_reach"].impression_conversion_ratio
    )
    assert by_id["high_resonance"].outlier_score > by_id["hollow_reach"].outlier_score


def test_sqlite_historical_author_baseline_and_v1_migration(tmp_path: Path) -> None:
    """Verify v1 DB migrates cleanly and cached history across datasets improves author scoring."""
    db_path = tmp_path / "legacy.db"

    # 1. Create a v1-like DB missing the new post_scores columns.
    conn = sqlite3.connect(str(db_path))
    conn.execute(f"PRAGMA application_id = {OUTLIER_DB_APPLICATION_ID};")
    conn.execute("PRAGMA user_version = 1;")
    conn.executescript(
        """
        CREATE TABLE datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL DEFAULT 'mixed',
            region TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE users (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            name TEXT NOT NULL DEFAULT '',
            location TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            followers_count INTEGER NOT NULL DEFAULT 0,
            following_count INTEGER NOT NULL DEFAULT 0,
            tweet_count INTEGER NOT NULL DEFAULT 0,
            verified_type TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '',
            fetched_at TEXT NOT NULL
        );
        CREATE TABLE posts (
            id TEXT PRIMARY KEY,
            author_id TEXT NOT NULL,
            text TEXT NOT NULL,
            created_at TEXT NOT NULL,
            lang TEXT NOT NULL DEFAULT '',
            conversation_id TEXT NOT NULL DEFAULT '',
            is_reply INTEGER NOT NULL DEFAULT 0,
            is_retweet INTEGER NOT NULL DEFAULT 0,
            is_quote INTEGER NOT NULL DEFAULT 0,
            is_thread_root INTEGER NOT NULL DEFAULT 0,
            has_media INTEGER NOT NULL DEFAULT 0,
            media_types TEXT NOT NULL DEFAULT '[]',
            has_url INTEGER NOT NULL DEFAULT 0,
            like_count INTEGER NOT NULL DEFAULT 0,
            retweet_count INTEGER NOT NULL DEFAULT 0,
            reply_count INTEGER NOT NULL DEFAULT 0,
            quote_count INTEGER NOT NULL DEFAULT 0,
            bookmark_count INTEGER NOT NULL DEFAULT 0,
            impression_count INTEGER NOT NULL DEFAULT 0,
            raw_json TEXT NOT NULL DEFAULT '',
            fetched_at TEXT NOT NULL
        );
        CREATE TABLE dataset_posts (
            dataset_id INTEGER NOT NULL,
            post_id TEXT NOT NULL,
            added_at TEXT NOT NULL,
            PRIMARY KEY (dataset_id, post_id)
        );
        CREATE TABLE fetch_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER,
            endpoint TEXT NOT NULL,
            query_or_target TEXT NOT NULL,
            posts_fetched INTEGER NOT NULL DEFAULT 0,
            new_posts_inserted INTEGER NOT NULL DEFAULT 0,
            users_fetched INTEGER NOT NULL DEFAULT 0,
            counts_requests INTEGER NOT NULL DEFAULT 0,
            estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
            status TEXT NOT NULL DEFAULT 'completed',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE post_scores (
            dataset_id INTEGER NOT NULL,
            post_id TEXT NOT NULL,
            weighted_engagement REAL NOT NULL,
            engagement_rate REAL NOT NULL,
            impression_engagement_rate REAL,
            author_median_engagement REAL,
            author_outlier_ratio REAL,
            dataset_outlier_ratio REAL NOT NULL,
            outlier_score REAL NOT NULL,
            tier TEXT NOT NULL,
            features_json TEXT NOT NULL,
            scored_at TEXT NOT NULL,
            PRIMARY KEY (dataset_id, post_id)
        );
        """
    )
    conn.commit()
    conn.close()

    # 2. Open with OutlierDB -> automatic v2 migration + cross-dataset author history.
    with OutlierDB(db_path) as db:
        u1 = _make_user("u1", 5_000)
        u2 = _make_user("u2", 5_000)
        db.upsert_users([u1, u2])

        ds_old = db.get_or_create_dataset("history-ds")
        old_posts = [
            _make_post(f"hist_{i}", "u1", f"Old baseline {i}", likes=15, bookmarks=2)
            for i in range(6)
        ]
        db.upsert_posts(ds_old, old_posts)

        ds_new = db.get_or_create_dataset("new-ds")
        new_posts = [
            # Only ONE post from u1 in ds_new, but it's 10x above u1's historical median!
            _make_post(
                "u1_breakout",
                "u1",
                "Gran hallazgo técnico con 3 datos.",
                likes=180,
                bookmarks=120,
            ),
            *[
                _make_post(f"u2_{i}", "u2", f"Post de otro autor {i}", likes=60, bookmarks=10)
                for i in range(6)
            ],
        ]
        db.upsert_posts(ds_new, new_posts)

        items = db.get_dataset_posts(ds_new)
        history = db.get_author_historical_posts([it.author.id for it in items])
        scores = score_dataset(ds_new, items, author_history=history)
        db.save_scores(ds_new, scores)
        loaded = db.get_scored_posts(ds_new)

    by_id = {s.post.id: s.score for s in loaded}
    # Without cross-dataset history, author_sample_size would be 0. With history, it's 6!
    assert by_id["u1_breakout"].author_sample_size == 6
    assert by_id["u1_breakout"].author_weight > 0.5
    assert by_id["u1_breakout"].author_outlier_ratio is not None
    assert by_id["u1_breakout"].author_outlier_ratio > 15.0
    assert by_id["u1_breakout"].tier == "outlier"


def test_fisher_exact_author_diversity_and_within_author_lifts() -> None:
    # Exact Fisher p-value sanity checks.
    assert fisher_exact_two_sided(8, 0, 0, 8) < 0.001
    assert fisher_exact_two_sided(4, 4, 4, 4) == 1.0

    # Build a dataset where author A dominates 6 outliers with hashtags, while 3 other authors'
    # outliers NEVER use hashtags, and ALL authors' outliers use numbered lists while their
    # baseline posts don't.
    authors = [_make_user(f"a{i}", 6_000) for i in range(4)]
    items: list[PostWithAuthor] = []
    pid = 1

    # Author 0: 6 outliers (all with #hashtags AND list), 5 baseline (with #hashtags, NO list)
    for _ in range(6):
        items.append(
            PostWithAuthor(
                post=_make_post(
                    f"p_{pid}",
                    "a0",
                    "3 reglas clave #tech\n1. Paso uno\n2. Paso dos",
                    likes=400,
                    bookmarks=260,
                    retweets=70,
                ),
                author=authors[0],
            )
        )
        pid += 1
    for _ in range(5):
        items.append(
            PostWithAuthor(
                post=_make_post(
                    f"p_{pid}",
                    "a0",
                    "Actualización corta del día #tech",
                    likes=30,
                    bookmarks=3,
                    retweets=2,
                ),
                author=authors[0],
            )
        )
        pid += 1

    # Authors 1..3: 1 outlier each (NO hashtags, WITH list), 5 baseline each (NO hashtags, NO list)
    for idx in (1, 2, 3):
        items.append(
            PostWithAuthor(
                post=_make_post(
                    f"p_{pid}",
                    f"a{idx}",
                    "2 cambios que duplicaron el rendimiento\n1. Caché\n2. Índices",
                    likes=380,
                    bookmarks=240,
                    retweets=65,
                ),
                author=authors[idx],
            )
        )
        pid += 1
        for _ in range(5):
            items.append(
                PostWithAuthor(
                    post=_make_post(
                        f"p_{pid}",
                        f"a{idx}",
                        "Nota rápida de miércoles.",
                        likes=28,
                        bookmarks=2,
                        retweets=1,
                    ),
                    author=authors[idx],
                )
            )
            pid += 1

    scores = score_dataset(1, items)
    item_map = {it.post.id: it for it in items}
    scored = [
        ScoredPost(post=item_map[s.post_id].post, author=item_map[s.post_id].author, score=s)
        for s in scores
    ]

    stats = compute_comparative_stats(scored)
    lifts = {t["key"]: t for t in stats["trait_lifts"]}

    # Raw hashtag delta is inflated (+41.7 pp) because a0 wrote 6/9 outliers,
    # whereas within-author delta is EXACTLY 0.0 pp (a0 uses hashtags in BOTH hits & flops)!
    assert lifts["has_hashtags"]["delta_pp"] > 30.0
    assert lifts["has_hashtags"]["within_author_delta_pp"] == 0.0
    assert abs(lifts["has_hashtags"]["author_weighted_delta_pp"]) < 5.0

    # Meanwhile, list structure is a TRUE causal differentiator across ALL 4 authors!
    assert lifts["has_list_structure"]["within_author_delta_pp"] == 100.0
    assert lifts["has_list_structure"]["confidence"] == "high"
    assert lifts["has_list_structure"]["p_value"] < 0.001

    # Diversity cap in report._select_samples prevents a0 from taking more than 2 slots when capped.
    top_sample, _ = _select_samples(scored, top_n=5, baseline_n=4, max_per_author=2)
    a0_count = sum(1 for s in top_sample if s.author.id == "a0")
    assert a0_count == 2
    assert len({s.author.id for s in top_sample}) == 4


def test_adversarial_ground_truth_benchmark_precision_at_k() -> None:
    """End-to-end Precision@K benchmark against a noisy multi-tier universe with traps."""
    rng = random.Random(2026)
    tiers = [350, 1_500, 6_000, 25_000, 150_000]
    items: list[PostWithAuthor] = []
    ground_truth_outliers: set[str] = set()
    trap_ids: set[str] = set()
    pid = 1

    # 1. Generate 75 baseline posts across 15 authors spanning 5 follower tiers.
    authors: list[UserRecord] = []
    for t_idx, followers in enumerate(tiers):
        for a_num in range(3):
            u = _make_user(f"bench_{t_idx}_{a_num}", followers)
            authors.append(u)
            base_likes = 0.14 * (followers**0.72)
            for _ in range(5):
                likes = max(1, int(round(base_likes * math.exp(rng.gauss(0.0, 0.25)))))
                bookmarks = max(0, int(round(likes * rng.uniform(0.10, 0.22))))
                items.append(
                    PostWithAuthor(
                        post=_make_post(
                            f"base_{pid}",
                            u.id,
                            "Comentario breve sin estructura especial.",
                            likes=likes,
                            replies=max(0, likes // 14),
                            retweets=max(0, likes // 12),
                            bookmarks=bookmarks,
                            impressions=max(200, likes * 55),
                            hours_ago=rng.uniform(24.0, 120.0),
                        ),
                        author=u,
                    )
                )
                pid += 1

    # 2. Inject 10 TRUE outliers across ALL 5 follower tiers (2 per tier).
    for t_idx, followers in enumerate(tiers):
        for k in range(2):
            u = authors[t_idx * 3 + k]
            base_likes = 0.14 * (followers**0.72)
            mult = rng.uniform(5.0, 9.0)
            likes = max(25, int(round(base_likes * mult)))
            bookmarks = int(round(likes * rng.uniform(0.55, 0.85)))
            out_id = f"true_out_{t_idx}_{k}"
            ground_truth_outliers.add(out_id)
            items.append(
                PostWithAuthor(
                    post=_make_post(
                        out_id,
                        u.id,
                        "La mayoría ignora estas 3 métricas:\n1. Retención\n2. Guardados\n3. Costo",
                        likes=likes,
                        replies=max(5, likes // 12),
                        retweets=max(8, likes // 5),
                        quotes=max(2, likes // 15),
                        bookmarks=bookmarks,
                        impressions=max(1_000, likes * 32),
                        hours_ago=rng.uniform(6.0, 72.0),
                    ),
                    author=u,
                )
            )

    # 3. Inject 5 ADVERSARIAL TRAPS that fool naive algorithms:
    # Trap A: Rage-bait ratioed post
    items.append(
        PostWithAuthor(
            post=_make_post(
                "trap_rage",
                authors[6].id,
                "Post polémico vacío para pelear.",
                likes=60,
                replies=500,
                retweets=15,
                quotes=180,
                bookmarks=3,
                impressions=140_000,
                hours_ago=36.0,
            ),
            author=authors[6],
        )
    )
    trap_ids.add("trap_rage")

    # Trap B: Giveaway / DM-bait post
    items.append(
        PostWithAuthor(
            post=_make_post(
                "trap_giveaway",
                authors[7].id,
                "Comenta 'GUIA' y te lo envío por DM! Sorteo de 5 accesos.",
                likes=450,
                replies=600,
                retweets=350,
                quotes=12,
                bookmarks=180,
                impressions=60_000,
                hours_ago=30.0,
            ),
            author=authors[7],
        )
    )
    trap_ids.add("trap_giveaway")

    # Trap C: Mega-account mediocre post with huge raw likes (~900 likes on 150k followers)
    items.append(
        PostWithAuthor(
            post=_make_post(
                "trap_mega_mediocre",
                authors[14].id,
                "Noticia genérica del día https://example.com/news",
                likes=900,
                replies=40,
                retweets=75,
                quotes=10,
                bookmarks=80,
                impressions=70_000,
                hours_ago=48.0,
            ),
            author=authors[14],
        )
    )
    trap_ids.add("trap_mega_mediocre")

    # Trap D: Immature 15-minute post with 5 likes on micro account
    items.append(
        PostWithAuthor(
            post=_make_post(
                "trap_immature",
                authors[2].id,
                "Probando idea nueva ahora mismo.",
                likes=5,
                replies=1,
                retweets=0,
                bookmarks=2,
                impressions=120,
                hours_ago=0.25,
            ),
            author=authors[2],
        )
    )
    trap_ids.add("trap_immature")

    # Trap E: Hollow-reach post (pushed by external RT, terrible conversion)
    items.append(
        PostWithAuthor(
            post=_make_post(
                "trap_hollow",
                authors[8].id,
                "Frase genérica que citó alguien famoso.",
                likes=140,
                replies=6,
                retweets=10,
                quotes=2,
                bookmarks=6,
                impressions=600_000,
                hours_ago=48.0,
            ),
            author=authors[8],
        )
    )
    trap_ids.add("trap_hollow")

    scores = score_dataset(1, items)
    by_id = {s.post_id: s for s in scores}

    # Check Precision@K where K = len(ground_truth_outliers) = 10.
    k = len(ground_truth_outliers)
    top_k_ids = {s.post_id for s in scores[:k]}
    precision_at_k = len(top_k_ids & ground_truth_outliers) / k
    assert precision_at_k >= 0.90, f"Precision@{k} too low: {precision_at_k:.2f} (top={top_k_ids})"

    # Zero traps may be classified as 'outlier'!
    for tid in trap_ids:
        assert by_id[tid].tier != "outlier", f"Trap {tid} leaked into outlier tier!"
