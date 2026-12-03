"""SQLite local storage and cache layer for Outlier."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

from outlier.models import (
    FetchRunSummary,
    PostRecord,
    PostScoreRecord,
    PostWithAuthor,
    ScoredPost,
    StructuralFeatures,
    UserRecord,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT 'mixed',
    region TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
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

CREATE INDEX IF NOT EXISTS idx_users_username_lower ON users (lower(username));

CREATE TABLE IF NOT EXISTS posts (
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
    fetched_at TEXT NOT NULL,
    FOREIGN KEY (author_id) REFERENCES users (id)
);

CREATE INDEX IF NOT EXISTS idx_posts_author_id ON posts (author_id);
CREATE INDEX IF NOT EXISTS idx_posts_created_at ON posts (created_at);

CREATE TABLE IF NOT EXISTS dataset_posts (
    dataset_id INTEGER NOT NULL,
    post_id TEXT NOT NULL,
    added_at TEXT NOT NULL,
    PRIMARY KEY (dataset_id, post_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE,
    FOREIGN KEY (post_id) REFERENCES posts (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS fetch_runs (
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
    created_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS post_scores (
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
    PRIMARY KEY (dataset_id, post_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE,
    FOREIGN KEY (post_id) REFERENCES posts (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_post_scores_dataset_score
    ON post_scores (dataset_id, outlier_score DESC);
"""


OUTLIER_DB_APPLICATION_ID = 0x4F55544C  # ASCII "OUTL"
OUTLIER_DB_USER_VERSION = 1


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def validate_outlier_db(db_path: Path) -> tuple[bool, str]:
    """Verify read-only that `db_path` is a SQLite DB stamped with Outlier's application_id."""
    if not db_path.exists():
        return False, f"No Outlier database found at {db_path}."
    if db_path.is_symlink():
        return False, f"Refusing to trust symlinked database path: {db_path}."
    if not db_path.is_file():
        return False, f"Expected a database file at {db_path}."

    uri = f"file:{quote(str(db_path.resolve()))}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True)
        row = conn.execute("PRAGMA application_id;").fetchone()
    except sqlite3.Error as exc:
        return False, f"{db_path} is not a readable SQLite database ({exc})."
    finally:
        if conn is not None:
            conn.close()

    app_id = int(row[0]) if row else 0
    if app_id != OUTLIER_DB_APPLICATION_ID:
        return (
            False,
            f"{db_path} does not have Outlier's SQLite application_id "
            f"(found 0x{app_id:08X}, expected 0x{OUTLIER_DB_APPLICATION_ID:08X}).",
        )
    return True, "ok"


class OutlierDB:
    """Thin, deterministic SQLite persistence layer."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")

    def __enter__(self) -> OutlierDB:
        self.init_schema()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def init_schema(self) -> None:
        self.conn.execute(f"PRAGMA application_id = {OUTLIER_DB_APPLICATION_ID};")
        self.conn.execute(f"PRAGMA user_version = {OUTLIER_DB_USER_VERSION};")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    # ---- Datasets ----

    def get_or_create_dataset(
        self,
        name: str,
        *,
        description: str = "",
        source_type: str = "mixed",
        region: str | None = None,
    ) -> int:
        now = utc_now_iso()
        row = self.conn.execute(
            "SELECT id, description, region FROM datasets WHERE name = ?",
            (name,),
        ).fetchone()
        if row is not None:
            new_desc = description or row["description"]
            new_region = region if region is not None else row["region"]
            self.conn.execute(
                "UPDATE datasets SET description = ?, region = ?, updated_at = ? WHERE id = ?",
                (new_desc, new_region, now, row["id"]),
            )
            self.conn.commit()
            return int(row["id"])

        cur = self.conn.execute(
            """
            INSERT INTO datasets (name, description, source_type, region, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, description, source_type, region, now, now),
        )
        self.conn.commit()
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def get_dataset(self, name: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM datasets WHERE name = ?",
            (name,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_datasets(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT
                d.id,
                d.name,
                d.description,
                d.source_type,
                d.region,
                d.created_at,
                d.updated_at,
                COUNT(DISTINCT dp.post_id) AS post_count,
                COUNT(DISTINCT ps.post_id) AS scored_count,
                SUM(CASE WHEN ps.tier = 'outlier' THEN 1 ELSE 0 END) AS outlier_count
            FROM datasets d
            LEFT JOIN dataset_posts dp ON dp.dataset_id = d.id
            LEFT JOIN post_scores ps
                ON ps.dataset_id = d.id AND ps.post_id = dp.post_id
            GROUP BY d.id
            ORDER BY d.updated_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    # ---- Users ----

    def upsert_users(self, users: list[UserRecord]) -> int:
        if not users:
            return 0
        now = utc_now_iso()
        rows = [
            (
                u.id,
                u.username,
                u.name,
                u.location,
                u.description,
                u.followers_count,
                u.following_count,
                u.tweet_count,
                u.verified_type,
                u.created_at,
                u.fetched_at or now,
            )
            for u in users
        ]
        self.conn.executemany(
            """
            INSERT INTO users (
                id, username, name, location, description,
                followers_count, following_count, tweet_count,
                verified_type, created_at, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                username = excluded.username,
                name = excluded.name,
                location = excluded.location,
                description = excluded.description,
                followers_count = excluded.followers_count,
                following_count = excluded.following_count,
                tweet_count = excluded.tweet_count,
                verified_type = excluded.verified_type,
                created_at = CASE
                    WHEN excluded.created_at != '' THEN excluded.created_at
                    ELSE users.created_at
                END,
                fetched_at = excluded.fetched_at
            """,
            rows,
        )
        self.conn.commit()
        return len(rows)

    def get_cached_users_by_usernames(
        self,
        usernames: list[str],
        *,
        max_age_hours: int = 24,
    ) -> dict[str, UserRecord]:
        if not usernames:
            return {}
        normalized = [u.lstrip("@").lower() for u in usernames if u.strip()]
        if not normalized:
            return {}

        placeholders = ",".join("?" for _ in normalized)
        cutoff = (datetime.now(UTC) - timedelta(hours=max_age_hours)).isoformat(timespec="seconds")
        rows = self.conn.execute(
            f"""
            SELECT * FROM users
            WHERE lower(username) IN ({placeholders})
              AND fetched_at >= ?
            """,
            [*normalized, cutoff],
        ).fetchall()

        result: dict[str, UserRecord] = {}
        for row in rows:
            user = UserRecord(**dict(row))
            result[user.username.lower()] = user
        return result

    def get_latest_post_id_for_author(self, author_id: str) -> str | None:
        row = self.conn.execute(
            """
            SELECT id FROM posts
            WHERE author_id = ?
            ORDER BY CAST(id AS INTEGER) DESC
            LIMIT 1
            """,
            (author_id,),
        ).fetchone()
        return str(row["id"]) if row is not None else None

    # ---- Posts ----

    def upsert_posts(self, dataset_id: int, posts: list[PostRecord]) -> tuple[int, int]:
        """Upsert posts and associate them with `dataset_id`.

        Returns `(total_processed, newly_inserted_posts)`.
        """
        if not posts:
            return 0, 0

        now = utc_now_iso()
        ids = [p.id for p in posts]
        placeholders = ",".join("?" for _ in ids)
        existing_rows = self.conn.execute(
            f"SELECT id FROM posts WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        existing_ids = {str(r["id"]) for r in existing_rows}

        post_rows = [
            (
                p.id,
                p.author_id,
                p.text,
                p.created_at,
                p.lang,
                p.conversation_id,
                int(p.is_reply),
                int(p.is_retweet),
                int(p.is_quote),
                int(p.is_thread_root),
                int(p.has_media),
                json.dumps(p.media_types),
                int(p.has_url),
                p.like_count,
                p.retweet_count,
                p.reply_count,
                p.quote_count,
                p.bookmark_count,
                p.impression_count,
                p.raw_json,
                p.fetched_at or now,
            )
            for p in posts
        ]

        self.conn.executemany(
            """
            INSERT INTO posts (
                id, author_id, text, created_at, lang, conversation_id,
                is_reply, is_retweet, is_quote, is_thread_root,
                has_media, media_types, has_url,
                like_count, retweet_count, reply_count, quote_count,
                bookmark_count, impression_count, raw_json, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                text = excluded.text,
                is_thread_root = excluded.is_thread_root,
                has_media = excluded.has_media,
                media_types = excluded.media_types,
                has_url = excluded.has_url,
                like_count = excluded.like_count,
                retweet_count = excluded.retweet_count,
                reply_count = excluded.reply_count,
                quote_count = excluded.quote_count,
                bookmark_count = excluded.bookmark_count,
                impression_count = excluded.impression_count,
                raw_json = CASE
                    WHEN excluded.raw_json != '' THEN excluded.raw_json
                    ELSE posts.raw_json
                END,
                fetched_at = excluded.fetched_at
            """,
            post_rows,
        )

        self.conn.executemany(
            """
            INSERT OR IGNORE INTO dataset_posts (dataset_id, post_id, added_at)
            VALUES (?, ?, ?)
            """,
            [(dataset_id, p.id, now) for p in posts],
        )

        self.conn.execute(
            "UPDATE datasets SET updated_at = ? WHERE id = ?",
            (now, dataset_id),
        )
        self.conn.commit()

        newly_inserted = sum(1 for p in posts if p.id not in existing_ids)
        return len(posts), newly_inserted

    def get_dataset_posts(
        self,
        dataset_id: int,
        *,
        exclude_retweets: bool = True,
    ) -> list[PostWithAuthor]:
        where_rt = "AND p.is_retweet = 0" if exclude_retweets else ""
        rows = self.conn.execute(
            f"""
            SELECT
                p.id AS p_id,
                p.author_id AS p_author_id,
                p.text AS p_text,
                p.created_at AS p_created_at,
                p.lang AS p_lang,
                p.conversation_id AS p_conversation_id,
                p.is_reply AS p_is_reply,
                p.is_retweet AS p_is_retweet,
                p.is_quote AS p_is_quote,
                p.is_thread_root AS p_is_thread_root,
                p.has_media AS p_has_media,
                p.media_types AS p_media_types,
                p.has_url AS p_has_url,
                p.like_count AS p_like_count,
                p.retweet_count AS p_retweet_count,
                p.reply_count AS p_reply_count,
                p.quote_count AS p_quote_count,
                p.bookmark_count AS p_bookmark_count,
                p.impression_count AS p_impression_count,
                p.fetched_at AS p_fetched_at,
                u.id AS u_id,
                u.username AS u_username,
                u.name AS u_name,
                u.location AS u_location,
                u.description AS u_description,
                u.followers_count AS u_followers_count,
                u.following_count AS u_following_count,
                u.tweet_count AS u_tweet_count,
                u.verified_type AS u_verified_type,
                u.created_at AS u_created_at,
                u.fetched_at AS u_fetched_at
            FROM dataset_posts dp
            JOIN posts p ON p.id = dp.post_id
            JOIN users u ON u.id = p.author_id
            WHERE dp.dataset_id = ? {where_rt}
            ORDER BY p.created_at DESC
            """,
            (dataset_id,),
        ).fetchall()

        items: list[PostWithAuthor] = []
        for r in rows:
            post = PostRecord(
                id=r["p_id"],
                author_id=r["p_author_id"],
                text=r["p_text"],
                created_at=r["p_created_at"],
                lang=r["p_lang"],
                conversation_id=r["p_conversation_id"],
                is_reply=bool(r["p_is_reply"]),
                is_retweet=bool(r["p_is_retweet"]),
                is_quote=bool(r["p_is_quote"]),
                is_thread_root=bool(r["p_is_thread_root"]),
                has_media=bool(r["p_has_media"]),
                media_types=json.loads(r["p_media_types"] or "[]"),
                has_url=bool(r["p_has_url"]),
                like_count=r["p_like_count"],
                retweet_count=r["p_retweet_count"],
                reply_count=r["p_reply_count"],
                quote_count=r["p_quote_count"],
                bookmark_count=r["p_bookmark_count"],
                impression_count=r["p_impression_count"],
                fetched_at=r["p_fetched_at"],
            )
            author = UserRecord(
                id=r["u_id"],
                username=r["u_username"],
                name=r["u_name"],
                location=r["u_location"],
                description=r["u_description"],
                followers_count=r["u_followers_count"],
                following_count=r["u_following_count"],
                tweet_count=r["u_tweet_count"],
                verified_type=r["u_verified_type"],
                created_at=r["u_created_at"],
                fetched_at=r["u_fetched_at"],
            )
            items.append(PostWithAuthor(post=post, author=author))
        return items

    # ---- Scores ----

    def save_scores(self, dataset_id: int, scores: list[PostScoreRecord]) -> None:
        now = utc_now_iso()
        self.conn.execute("DELETE FROM post_scores WHERE dataset_id = ?", (dataset_id,))
        rows = [
            (
                dataset_id,
                s.post_id,
                s.weighted_engagement,
                s.engagement_rate,
                s.impression_engagement_rate,
                s.author_median_engagement,
                s.author_outlier_ratio,
                s.dataset_outlier_ratio,
                s.outlier_score,
                s.tier,
                s.features.model_dump_json(),
                s.scored_at or now,
            )
            for s in scores
        ]
        self.conn.executemany(
            """
            INSERT INTO post_scores (
                dataset_id, post_id, weighted_engagement, engagement_rate,
                impression_engagement_rate, author_median_engagement,
                author_outlier_ratio, dataset_outlier_ratio,
                outlier_score, tier, features_json, scored_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def get_scored_posts(
        self,
        dataset_id: int,
        *,
        tiers: list[str] | None = None,
        limit: int | None = None,
    ) -> list[ScoredPost]:
        params: list[Any] = [dataset_id]
        tier_clause = ""
        if tiers:
            placeholders = ",".join("?" for _ in tiers)
            tier_clause = f"AND ps.tier IN ({placeholders})"
            params.extend(tiers)

        limit_clause = ""
        if limit is not None:
            limit_clause = "LIMIT ?"
            params.append(limit)

        rows = self.conn.execute(
            f"""
            SELECT
                ps.*,
                p.id AS p_id,
                p.author_id AS p_author_id,
                p.text AS p_text,
                p.created_at AS p_created_at,
                p.lang AS p_lang,
                p.conversation_id AS p_conversation_id,
                p.is_reply AS p_is_reply,
                p.is_retweet AS p_is_retweet,
                p.is_quote AS p_is_quote,
                p.is_thread_root AS p_is_thread_root,
                p.has_media AS p_has_media,
                p.media_types AS p_media_types,
                p.has_url AS p_has_url,
                p.like_count AS p_like_count,
                p.retweet_count AS p_retweet_count,
                p.reply_count AS p_reply_count,
                p.quote_count AS p_quote_count,
                p.bookmark_count AS p_bookmark_count,
                p.impression_count AS p_impression_count,
                p.fetched_at AS p_fetched_at,
                u.id AS u_id,
                u.username AS u_username,
                u.name AS u_name,
                u.location AS u_location,
                u.description AS u_description,
                u.followers_count AS u_followers_count,
                u.following_count AS u_following_count,
                u.tweet_count AS u_tweet_count,
                u.verified_type AS u_verified_type,
                u.created_at AS u_created_at,
                u.fetched_at AS u_fetched_at
            FROM post_scores ps
            JOIN posts p ON p.id = ps.post_id
            JOIN users u ON u.id = p.author_id
            WHERE ps.dataset_id = ? {tier_clause}
            ORDER BY ps.outlier_score DESC, ps.weighted_engagement DESC
            {limit_clause}
            """,
            params,
        ).fetchall()

        results: list[ScoredPost] = []
        for r in rows:
            post = PostRecord(
                id=r["p_id"],
                author_id=r["p_author_id"],
                text=r["p_text"],
                created_at=r["p_created_at"],
                lang=r["p_lang"],
                conversation_id=r["p_conversation_id"],
                is_reply=bool(r["p_is_reply"]),
                is_retweet=bool(r["p_is_retweet"]),
                is_quote=bool(r["p_is_quote"]),
                is_thread_root=bool(r["p_is_thread_root"]),
                has_media=bool(r["p_has_media"]),
                media_types=json.loads(r["p_media_types"] or "[]"),
                has_url=bool(r["p_has_url"]),
                like_count=r["p_like_count"],
                retweet_count=r["p_retweet_count"],
                reply_count=r["p_reply_count"],
                quote_count=r["p_quote_count"],
                bookmark_count=r["p_bookmark_count"],
                impression_count=r["p_impression_count"],
                fetched_at=r["p_fetched_at"],
            )
            author = UserRecord(
                id=r["u_id"],
                username=r["u_username"],
                name=r["u_name"],
                location=r["u_location"],
                description=r["u_description"],
                followers_count=r["u_followers_count"],
                following_count=r["u_following_count"],
                tweet_count=r["u_tweet_count"],
                verified_type=r["u_verified_type"],
                created_at=r["u_created_at"],
                fetched_at=r["u_fetched_at"],
            )
            score = PostScoreRecord(
                dataset_id=r["dataset_id"],
                post_id=r["post_id"],
                weighted_engagement=r["weighted_engagement"],
                engagement_rate=r["engagement_rate"],
                impression_engagement_rate=r["impression_engagement_rate"],
                author_median_engagement=r["author_median_engagement"],
                author_outlier_ratio=r["author_outlier_ratio"],
                dataset_outlier_ratio=r["dataset_outlier_ratio"],
                outlier_score=r["outlier_score"],
                tier=r["tier"],
                features=StructuralFeatures.model_validate_json(r["features_json"]),
                scored_at=r["scored_at"],
            )
            results.append(ScoredPost(post=post, author=author, score=score))
        return results

    # ---- Fetch Runs & Usage ----

    def record_fetch_run(self, dataset_id: int | None, run: FetchRunSummary) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO fetch_runs (
                dataset_id, endpoint, query_or_target,
                posts_fetched, new_posts_inserted, users_fetched,
                counts_requests, estimated_cost_usd, status, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                run.endpoint,
                run.query_or_target,
                run.posts_fetched,
                run.new_posts_inserted,
                run.users_fetched,
                run.counts_requests,
                run.estimated_cost_usd,
                run.status,
                run.notes,
                utc_now_iso(),
            ),
        )
        self.conn.commit()
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def get_usage_summary(self, *, recent_limit: int = 15) -> dict[str, Any]:
        totals = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_runs,
                COALESCE(SUM(posts_fetched), 0) AS total_posts_fetched,
                COALESCE(SUM(users_fetched), 0) AS total_users_fetched,
                COALESCE(SUM(counts_requests), 0) AS total_counts_requests,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_estimated_cost_usd
            FROM fetch_runs
            WHERE status != 'dry_run'
            """
        ).fetchone()

        recent = self.conn.execute(
            """
            SELECT
                fr.*,
                d.name AS dataset_name
            FROM fetch_runs fr
            LEFT JOIN datasets d ON d.id = fr.dataset_id
            ORDER BY fr.created_at DESC, fr.id DESC
            LIMIT ?
            """,
            (recent_limit,),
        ).fetchall()

        return {
            "totals": dict(totals) if totals is not None else {},
            "recent_runs": [dict(r) for r in recent],
        }
