"""Deterministic outlier scoring and structural feature extraction (100% local)."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from datetime import datetime
from typing import Any

from outlier.models import (
    PostRecord,
    PostScoreRecord,
    PostWithAuthor,
    ScoredPost,
    StructuralFeatures,
    Tier,
)
from outlier.regions import RegionProfile, classify_region_match

# Engagement weights: bookmarks & quotes carry higher signal of durable value than passive likes.
WEIGHT_LIKE = 1.0
WEIGHT_REPLY = 2.5
WEIGHT_RETWEET = 3.0
WEIGHT_QUOTE = 4.0
WEIGHT_BOOKMARK = 4.0

MIN_FOLLOWER_FLOOR = 250
MIN_AUTHOR_POSTS_FOR_MEDIAN = 3

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_STARTS_NUMBER_RE = re.compile(r"^\s*(?:\d+[.)]?|\$\d+|\d+%)\b")
_LIST_LINE_RE = re.compile(r"^\s*(?:[-•*→▸▪]|\d+[.):])\s+\S+")

_CONTRARIAN_CUES = (
    "unpopular",
    "stop ",
    "don't ",
    "dont ",
    "never ",
    "nobody ",
    "most people",
    "hot take",
    "myth",
    "wrong",
    "overrated",
    "underrated",
    "deja de",
    "nadie ",
    "la mayoría",
    "la mayoria",
    "el error",
    "error común",
    "error comun",
    "mentira",
    "mito",
    "sobrevalorad",
    "infravalorad",
    "no necesitas",
    "no hagas",
    "la verdad sobre",
    "contrario a",
    "impopular",
)

_PERSONAL_CUES = (
    "i ",
    "i've ",
    "i'm ",
    "my ",
    "we ",
    "our ",
    "after ",
    "last week",
    "yesterday",
    "today i",
    "hoy ",
    "ayer ",
    "hace ",
    "después de",
    "despues de",
    "llevo ",
    "pasé ",
    "pase ",
    "aprendí",
    "aprendi",
    "construí",
    "construi",
    "probé",
    "probe",
    "mi ",
    "mis ",
    "en mi experiencia",
)

_CTA_CUES = (
    "bookmark",
    "save this",
    "repost",
    "retweet",
    "follow ",
    "thread",
    "guarda esto",
    "guárdalo",
    "guardalo",
    "hilo",
    "abro hilo",
    "comparte",
    "comenta",
    "sígueme",
    "sigueme",
    "🧵",
    "👇",
)

_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def compute_weighted_engagement(post: PostRecord) -> float:
    return round(
        post.like_count * WEIGHT_LIKE
        + post.reply_count * WEIGHT_REPLY
        + post.retweet_count * WEIGHT_RETWEET
        + post.quote_count * WEIGHT_QUOTE
        + post.bookmark_count * WEIGHT_BOOKMARK,
        2,
    )


def extract_features(
    item: PostWithAuthor,
    *,
    region: RegionProfile | None = None,
) -> StructuralFeatures:
    """Extract deterministic linguistic & structural features from a post."""
    post = item.post
    author = item.author

    text_no_urls = _URL_RE.sub("", post.text).strip()
    raw_lines = post.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    non_empty_lines = [ln.strip() for ln in raw_lines if ln.strip()]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", post.text.strip()) if p.strip()]

    hook = non_empty_lines[0] if non_empty_lines else ""
    hook_lower = hook.lower()
    text_lower = post.text.lower()

    words = [w for w in text_no_urls.split() if w]
    hook_words = [w for w in _URL_RE.sub("", hook).split() if w]

    list_lines = sum(1 for ln in non_empty_lines if _LIST_LINE_RE.match(ln))
    has_list_structure = list_lines >= 2

    likes_denom = max(post.like_count, 1)
    bookmark_to_like = round(post.bookmark_count / likes_denom, 4)
    reply_to_like = round(post.reply_count / likes_denom, 4)
    share_to_like = round((post.retweet_count + post.quote_count) / likes_denom, 4)

    hour_utc: int | None = None
    day_of_week: str | None = None
    if post.created_at:
        try:
            dt = datetime.fromisoformat(post.created_at.replace("Z", "+00:00"))
            hour_utc = dt.hour
            day_of_week = _DAY_NAMES[dt.weekday()]
        except ValueError:
            pass

    region_match = classify_region_match(
        region=region,
        post_lang=post.lang,
        author_username=author.username,
        author_location=author.location,
        author_description=author.description,
    )

    return StructuralFeatures(
        char_count=len(post.text.strip()),
        word_count=len(words),
        line_count=len(non_empty_lines),
        paragraph_count=len(paragraphs),
        hook_char_count=len(hook),
        hook_word_count=len(hook_words),
        hook_starts_with_number=bool(_STARTS_NUMBER_RE.match(hook)),
        hook_starts_with_question=("?" in hook),
        hook_has_contrarian_cue=any(cue in hook_lower for cue in _CONTRARIAN_CUES),
        hook_has_personal_cue=any(
            hook_lower.startswith(cue) or f" {cue}" in hook_lower for cue in _PERSONAL_CUES
        ),
        hook_ends_with_colon=hook.endswith(":") or hook.endswith("👇") or hook.endswith("🧵"),
        has_list_structure=has_list_structure,
        has_numbers=bool(_NUMBER_RE.search(text_no_urls)),
        has_question="?" in post.text,
        ends_with_question=post.text.strip().endswith("?"),
        has_cta=any(cue in text_lower for cue in _CTA_CUES),
        has_media=post.has_media,
        media_types=list(post.media_types),
        has_url=post.has_url or bool(_URL_RE.search(post.text)),
        is_long_form=len(post.text.strip()) > 280,
        is_quote=post.is_quote,
        is_thread_root=post.is_thread_root,
        bookmark_to_like_ratio=bookmark_to_like,
        reply_to_like_ratio=reply_to_like,
        share_to_like_ratio=share_to_like,
        hour_utc=hour_utc,
        day_of_week=day_of_week,
        region_match=region_match,
    )


def score_dataset(
    dataset_id: int,
    items: list[PostWithAuthor],
    *,
    region: RegionProfile | None = None,
    outlier_threshold: float = 2.2,
    min_outlier_weighted_engagement: float = 20.0,
) -> list[PostScoreRecord]:
    """Compute normalized outlier scores for every post in a dataset."""
    if not items:
        return []

    weighted_by_post: dict[str, float] = {}
    rate_by_post: dict[str, float] = {}
    author_engagements: dict[str, list[float]] = defaultdict(list)

    for item in items:
        w = compute_weighted_engagement(item.post)
        follower_floor = max(item.author.followers_count, MIN_FOLLOWER_FLOOR)
        rate = (w / follower_floor) * 1000.0
        weighted_by_post[item.post.id] = w
        rate_by_post[item.post.id] = rate
        author_engagements[item.author.id].append(w)

    non_zero_rates = [r for r in rate_by_post.values() if r > 0]
    dataset_median_rate = statistics.median(non_zero_rates) if non_zero_rates else 1.0
    dataset_median_rate = max(dataset_median_rate, 0.5)

    author_medians: dict[str, float] = {}
    for author_id, vals in author_engagements.items():
        if len(vals) >= MIN_AUTHOR_POSTS_FOR_MEDIAN:
            author_medians[author_id] = max(statistics.median(vals), 1.0)

    # Dynamic minimum weighted engagement floor so small demo/niche sets still work sensibly.
    all_weighted = sorted(weighted_by_post.values())
    median_weighted = statistics.median(all_weighted) if all_weighted else 0.0
    effective_min_weighted = min(min_outlier_weighted_engagement, max(median_weighted * 1.5, 5.0))

    results: list[PostScoreRecord] = []
    for item in items:
        post = item.post
        w = weighted_by_post[post.id]
        rate = rate_by_post[post.id]

        dataset_ratio = rate / dataset_median_rate
        author_med = author_medians.get(item.author.id)
        author_ratio = (w / author_med) if author_med is not None else None

        if author_ratio is not None:
            base_score = 0.65 * author_ratio + 0.35 * dataset_ratio
        else:
            base_score = dataset_ratio

        features = extract_features(item, region=region)

        # Gentle quality bonus (max +25%) rewarding saveable/shareable posts over passive likes.
        quality_bonus = 0.0
        if post.like_count >= 5:
            quality_bonus += min(features.bookmark_to_like_ratio * 0.45, 0.15)
            quality_bonus += min(features.share_to_like_ratio * 0.35, 0.10)

        outlier_score = round(base_score * (1.0 + quality_bonus), 3)

        impression_rate: float | None = None
        if post.impression_count > 0:
            impression_rate = round((w / post.impression_count) * 100.0, 4)

        tier = _assign_tier(
            outlier_score=outlier_score,
            weighted_engagement=w,
            outlier_threshold=outlier_threshold,
            min_weighted=effective_min_weighted,
        )

        results.append(
            PostScoreRecord(
                dataset_id=dataset_id,
                post_id=post.id,
                weighted_engagement=w,
                engagement_rate=round(rate, 4),
                impression_engagement_rate=impression_rate,
                author_median_engagement=round(author_med, 2) if author_med is not None else None,
                author_outlier_ratio=round(author_ratio, 3) if author_ratio is not None else None,
                dataset_outlier_ratio=round(dataset_ratio, 3),
                outlier_score=outlier_score,
                tier=tier,
                features=features,
            )
        )

    results.sort(key=lambda r: (r.outlier_score, r.weighted_engagement), reverse=True)
    return results


def _assign_tier(
    *,
    outlier_score: float,
    weighted_engagement: float,
    outlier_threshold: float,
    min_weighted: float,
) -> Tier:
    if outlier_score >= outlier_threshold and weighted_engagement >= min_weighted:
        return "outlier"
    if outlier_score >= 1.35:
        return "above_avg"
    if outlier_score >= 0.65:
        return "baseline"
    return "below_avg"


def _pct(items: list[ScoredPost], predicate: Any) -> float:
    if not items:
        return 0.0
    return round(100.0 * sum(1 for x in items if predicate(x)) / len(items), 1)


def _med(items: list[ScoredPost], getter: Any) -> float:
    if not items:
        return 0.0
    return round(float(statistics.median(getter(x) for x in items)), 2)


def compute_comparative_stats(scored: list[ScoredPost]) -> dict[str, Any]:
    """Compare structural traits of `outlier` posts against `baseline` + `below_avg` posts."""
    outliers = [s for s in scored if s.score.tier == "outlier"]
    above_avg = [s for s in scored if s.score.tier == "above_avg"]
    baseline = [s for s in scored if s.score.tier in ("baseline", "below_avg")]

    # Fallback if dataset is small and has no strict outliers yet: compare top 20% vs rest.
    used_top_quantile_fallback = False
    if not outliers and len(scored) >= 5:
        cutoff = max(1, len(scored) // 5)
        outliers = scored[:cutoff]
        baseline = scored[cutoff:]
        used_top_quantile_fallback = True

    bool_traits = [
        (
            "has_list_structure",
            "List / bullet structure",
            lambda s: s.score.features.has_list_structure,
        ),
        ("has_numbers", "Contains concrete numbers", lambda s: s.score.features.has_numbers),
        (
            "hook_starts_with_number",
            "Hook starts with number",
            lambda s: s.score.features.hook_starts_with_number,
        ),
        (
            "hook_has_contrarian_cue",
            "Contrarian / myth-busting hook",
            lambda s: s.score.features.hook_has_contrarian_cue,
        ),
        (
            "hook_has_personal_cue",
            "Personal / experience hook",
            lambda s: s.score.features.hook_has_personal_cue,
        ),
        (
            "hook_starts_with_question",
            "Question in hook",
            lambda s: s.score.features.hook_starts_with_question,
        ),
        (
            "hook_ends_with_colon",
            "Hook ends with colon/pointer",
            lambda s: s.score.features.hook_ends_with_colon,
        ),
        ("is_long_form", "Long-form (>280 chars)", lambda s: s.score.features.is_long_form),
        ("has_media", "Includes media (photo/video)", lambda s: s.score.features.has_media),
        ("has_url", "Includes external URL", lambda s: s.score.features.has_url),
        ("has_cta", "Includes CTA / thread cue", lambda s: s.score.features.has_cta),
        ("ends_with_question", "Ends with question", lambda s: s.score.features.ends_with_question),
    ]

    trait_lifts: list[dict[str, Any]] = []
    for key, label, pred in bool_traits:
        out_pct = _pct(outliers, pred)
        base_pct = _pct(baseline, pred)
        delta_pp = round(out_pct - base_pct, 1)
        trait_lifts.append(
            {
                "key": key,
                "label": label,
                "outlier_pct": out_pct,
                "baseline_pct": base_pct,
                "delta_pp": delta_pp,
            }
        )
    trait_lifts.sort(key=lambda t: abs(t["delta_pp"]), reverse=True)

    numeric_comparisons = [
        {
            "metric": "Median post length (chars)",
            "outlier": _med(outliers, lambda s: s.score.features.char_count),
            "baseline": _med(baseline, lambda s: s.score.features.char_count),
        },
        {
            "metric": "Median hook length (chars)",
            "outlier": _med(outliers, lambda s: s.score.features.hook_char_count),
            "baseline": _med(baseline, lambda s: s.score.features.hook_char_count),
        },
        {
            "metric": "Median non-empty lines",
            "outlier": _med(outliers, lambda s: s.score.features.line_count),
            "baseline": _med(baseline, lambda s: s.score.features.line_count),
        },
        {
            "metric": "Median bookmark/like ratio",
            "outlier": _med(outliers, lambda s: s.score.features.bookmark_to_like_ratio),
            "baseline": _med(baseline, lambda s: s.score.features.bookmark_to_like_ratio),
        },
        {
            "metric": "Median share/like ratio",
            "outlier": _med(outliers, lambda s: s.score.features.share_to_like_ratio),
            "baseline": _med(baseline, lambda s: s.score.features.share_to_like_ratio),
        },
        {
            "metric": "Median weighted engagement",
            "outlier": _med(outliers, lambda s: s.score.weighted_engagement),
            "baseline": _med(baseline, lambda s: s.score.weighted_engagement),
        },
    ]

    region_breakdown: dict[str, int] = defaultdict(int)
    for s in scored:
        region_breakdown[s.score.features.region_match] += 1

    return {
        "total_posts": len(scored),
        "tier_counts": {
            "outlier": sum(1 for s in scored if s.score.tier == "outlier"),
            "above_avg": len(above_avg),
            "baseline": sum(1 for s in scored if s.score.tier == "baseline"),
            "below_avg": sum(1 for s in scored if s.score.tier == "below_avg"),
        },
        "used_top_quantile_fallback": used_top_quantile_fallback,
        "outlier_sample_size": len(outliers),
        "baseline_sample_size": len(baseline),
        "numeric_comparisons": numeric_comparisons,
        "trait_lifts": trait_lifts,
        "region_breakdown": dict(region_breakdown),
    }
