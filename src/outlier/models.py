"""Domain models for Outlier."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Tier = Literal["outlier", "above_avg", "baseline", "below_avg"]


class UserRecord(BaseModel):
    id: str
    username: str
    name: str = ""
    location: str = ""
    description: str = ""
    followers_count: int = 0
    following_count: int = 0
    tweet_count: int = 0
    verified_type: str = ""
    created_at: str = ""
    fetched_at: str = ""


class PostRecord(BaseModel):
    id: str
    author_id: str
    text: str
    created_at: str
    lang: str = ""
    conversation_id: str = ""
    is_reply: bool = False
    is_retweet: bool = False
    is_quote: bool = False
    is_thread_root: bool = False
    has_media: bool = False
    media_types: list[str] = Field(default_factory=list)
    has_url: bool = False
    like_count: int = 0
    retweet_count: int = 0
    reply_count: int = 0
    quote_count: int = 0
    bookmark_count: int = 0
    impression_count: int = 0
    raw_json: str = ""
    fetched_at: str = ""


class PostWithAuthor(BaseModel):
    post: PostRecord
    author: UserRecord


class StructuralFeatures(BaseModel):
    char_count: int
    word_count: int
    line_count: int
    paragraph_count: int
    hook_char_count: int
    hook_word_count: int
    hook_starts_with_number: bool
    hook_starts_with_question: bool
    hook_has_contrarian_cue: bool
    hook_has_personal_cue: bool
    hook_ends_with_colon: bool
    has_list_structure: bool
    has_numbers: bool
    has_question: bool
    ends_with_question: bool
    has_cta: bool
    has_media: bool
    media_types: list[str] = Field(default_factory=list)
    has_url: bool
    is_long_form: bool
    is_quote: bool
    is_thread_root: bool
    bookmark_to_like_ratio: float
    reply_to_like_ratio: float
    share_to_like_ratio: float
    hour_utc: int | None = None
    day_of_week: str | None = None
    region_match: str = "untagged"


class PostScoreRecord(BaseModel):
    dataset_id: int
    post_id: str
    weighted_engagement: float
    engagement_rate: float
    impression_engagement_rate: float | None = None
    author_median_engagement: float | None = None
    author_outlier_ratio: float | None = None
    dataset_outlier_ratio: float
    outlier_score: float
    tier: Tier
    features: StructuralFeatures
    scored_at: str = ""


class ScoredPost(BaseModel):
    post: PostRecord
    author: UserRecord
    score: PostScoreRecord


class FetchRunSummary(BaseModel):
    endpoint: str
    query_or_target: str
    posts_fetched: int = 0
    new_posts_inserted: int = 0
    users_fetched: int = 0
    counts_requests: int = 0
    estimated_cost_usd: float = 0.0
    status: str = "completed"
    notes: str = ""


class CostEstimate(BaseModel):
    mode: Literal["query", "accounts"]
    target: str
    planned_posts: int
    estimated_new_users: int
    count_requests: int = 0
    recent_7d_total: int | None = None
    estimated_cost_usd: float
    worst_case_cost_usd: float
    notes: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
