"""Deterministic outlier scoring and structural feature extraction (100% local)."""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from x_outlier.models import (
    OutlierArchetype,
    PostRecord,
    PostScoreRecord,
    PostWithAuthor,
    ScoredPost,
    SemanticAnnotation,
    StructuralFeatures,
    Tier,
)
from x_outlier.regions import RegionProfile, classify_region_match

# Engagement weights: bookmarks & quotes carry higher signal of durable value than passive likes.
WEIGHT_LIKE = 1.0
WEIGHT_REPLY = 2.5
WEIGHT_RETWEET = 3.0
WEIGHT_QUOTE = 4.0
WEIGHT_BOOKMARK = 4.0

MIN_FOLLOWER_FLOOR = 250
PRIOR_POWER_LAW_ALPHA = 0.72
MIN_POWER_LAW_ALPHA = 0.30
MAX_POWER_LAW_ALPHA = 1.00

# Age / maturity curve parameters (X posts accrue most engagement in the first 6-24h).
MATURITY_HALF_LIFE_HOURS = 3.0
MATURITY_REF_HOURS = 48.0
MIN_MATURITY_HOURS = 2.0
MIN_MATURITY_FLOOR = 0.35

# Empirical Bayes shrinkage for author baseline vs dataset baseline.
MIN_AUTHOR_OTHER_POSTS = 2
AUTHOR_SHRINKAGE_K = 4.0
MAX_AUTHOR_WEIGHT = 0.80

# Empirical Bayes smoothing strengths.
IMPRESSION_PRIOR_COUNT = 200.0
RATIO_SMOOTHING_LIKES = 15.0

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_EXTERNAL_URL_RE = re.compile(
    r"https?://(?!(?:www\.)?(?:t\.co|x\.com|twitter\.com|pic\.x\.com|pic\.twitter\.com)/)\S+",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_STARTS_NUMBER_RE = re.compile(r"^\s*(?:\d+[.)]?|\$\d+|\d+%)\b")
_LIST_LINE_RE = re.compile(
    r"^\s*(?:[-•*+→▸▪✓✔✅☑✗✘❌🔹🔸👉➤➢➔]\ufe0f?|\d+[.):])\s+\S+"
)
_HASHTAG_RE = re.compile(r"(?<!\w)#[A-Za-z0-9_\u00C0-\u024F]+")
_MENTION_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{1,15}\b")


def _compile_word_cues(cues: tuple[str, ...]) -> re.Pattern[str]:
    """Compile word-boundary regexes so e.g. 'mito' never matches 'transmito'."""
    parts: list[str] = []
    for cue in cues:
        cleaned = cue.strip()
        if cleaned.endswith("*"):
            parts.append(rf"(?<!\w){re.escape(cleaned[:-1])}\w*")
        else:
            parts.append(rf"(?<!\w){re.escape(cleaned)}(?!\w)")
    return re.compile("|".join(parts), re.IGNORECASE)


_CONTRARIAN_RE = _compile_word_cues(
    (
        "unpopular",
        "stop",
        "don't",
        "dont",
        "never",
        "nobody",
        "most people",
        "hot take",
        "myth",
        "wrong",
        "overrated",
        "underrated",
        "deja de",
        "nadie",
        "la mayoría",
        "la mayoria",
        "el error",
        "error común",
        "error comun",
        "mentira",
        "mito",
        "sobrevalorad*",
        "infravalorad*",
        "no necesitas",
        "no hagas",
        "la verdad sobre",
        "contrario a",
        "impopular",
    )
)

_PERSONAL_RE = _compile_word_cues(
    (
        "i",
        "i've",
        "i'm",
        "my",
        "we",
        "our",
        "after i",
        "after we",
        "last week i",
        "yesterday i",
        "today i",
        "hoy probé",
        "hoy probe",
        "hoy migré",
        "hoy migre",
        "hoy lancé",
        "hoy lance",
        "después de",
        "despues de",
        "llevo",
        "pasé",
        "pase",
        "aprendí",
        "aprendi",
        "construí",
        "construi",
        "probé",
        "probe",
        "analicé",
        "analice",
        "dejé",
        "deje",
        "mi",
        "mis",
        "en mi experiencia",
    )
)

_CTA_WORD_RE = _compile_word_cues(
    (
        "bookmark",
        "save this",
        "repost",
        "retweet",
        "follow",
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
    )
)
_CTA_EMOJIS = ("🧵", "👇")

_ENGAGEMENT_BAIT_RES = (
    re.compile(r"(?<!\w)(?:giveaway|sorteo)(?!\w)", re.IGNORECASE),
    re.compile(
        r"(?<!\w)(?:comment|reply|comenta|responde)\s+"
        r"[\"'\u201c\u00ab]?[A-Za-z0-9_\-]{1,18}[\"'\u201d\u00bb]?\s+"
        r"(?:and\s+i(?:'ll|\s+will)|y\s+te\s+(?:lo\s+)?(?:env[ií]o|mando)|"
        r"para\s+(?:recibir|que\s+te)|to\s+get\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?:rt|retweet|repost)\s*(?:\+|&|and|y)\s*"
        r"(?:follow|s[ií]gueme|comment|comenta)(?!\w)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?:follow\s+(?:me|this)\s+(?:and|&|\+)\s+(?:rt|retweet|repost|comment)|"
        r"s[ií]gueme\s+y\s+(?:da\s+rt|rt|comenta))(?!\w)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?:dm\s+you\s+(?:the|this|my|a\s+copy)|"
        r"te\s+lo\s+(?:env[ií]o|mando)\s+por\s+dm)(?!\w)",
        re.IGNORECASE,
    ),
)

_THREAD_ROOT_RE = re.compile(
    r"(?:(?:^|\s)(?:\(?1/\d{1,2}\)?|1/)\s*$|\b(?:abro\s+hilo|a\s+thread|thread\s*:)\b)",
    re.IGNORECASE,
)

_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _parse_iso_utc(raw: str) -> datetime | None:
    if not raw or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def compute_age_hours(post: PostRecord) -> float | None:
    """Compute post age in hours at fetch time (`fetched_at - created_at`)."""
    created_dt = _parse_iso_utc(post.created_at)
    fetched_dt = _parse_iso_utc(post.fetched_at)
    if created_dt is None or fetched_dt is None:
        return None
    delta_seconds = (fetched_dt - created_dt).total_seconds()
    # Ignore impossible negative deltas (>5 min clock skew).
    if delta_seconds < -300.0:
        return None
    return round(max(0.0, delta_seconds / 3600.0), 2)


def compute_maturity_factor(age_hours: float | None) -> float:
    """Estimate fraction of lifetime engagement realized by `age_hours` in (0.35, 1.0]."""
    if age_hours is None:
        return 1.0
    if age_hours >= MATURITY_REF_HOURS:
        return 1.0
    ref_frac = MATURITY_REF_HOURS / (MATURITY_REF_HOURS + MATURITY_HALF_LIFE_HOURS)
    raw = (age_hours / (age_hours + MATURITY_HALF_LIFE_HOURS)) / ref_frac
    return round(_clamp(raw, MIN_MATURITY_FLOOR, 1.0), 4)


def detect_ratioed(post: PostRecord) -> bool:
    """Detect rage-bait / 'ratioed' posts with heavy replies/quotes and poor saveability."""
    likes_denom = max(post.like_count, 1)
    reply_to_like = post.reply_count / likes_denom
    bk_to_like = post.bookmark_count / likes_denom
    debate_to_like = (post.reply_count + post.quote_count) / likes_denom

    if post.reply_count >= 10 and reply_to_like >= 1.25 and bk_to_like < 0.15:
        return True
    if (
        (post.reply_count + post.quote_count) >= 15
        and debate_to_like >= 1.8
        and bk_to_like < 0.12
    ):
        return True
    return False


def detect_engagement_bait(text: str) -> bool:
    """Detect artificial engagement farming (giveaways, 'comment X for DM', 'RT + follow')."""
    return any(pattern.search(text) for pattern in _ENGAGEMENT_BAIT_RES)


def compute_weighted_engagement(post: PostRecord) -> float:
    """Raw weighted engagement sum."""
    return round(
        post.like_count * WEIGHT_LIKE
        + post.reply_count * WEIGHT_REPLY
        + post.retweet_count * WEIGHT_RETWEET
        + post.quote_count * WEIGHT_QUOTE
        + post.bookmark_count * WEIGHT_BOOKMARK,
        2,
    )


def compute_effective_weighted_engagement(
    post: PostRecord,
    *,
    is_ratioed_override: bool | None = None,
) -> float:
    """Weighted engagement with rage-bait reply/quote dampening on low-bookmark ratioed posts."""
    likes_denom = max(post.like_count, 1)
    bk_to_like = post.bookmark_count / likes_denom
    is_ratioed = detect_ratioed(post) if is_ratioed_override is None else is_ratioed_override

    effective_replies = float(post.reply_count)
    if is_ratioed or bk_to_like < 0.15:
        reply_cap = max(post.like_count * 1.0, 15.0)
        if effective_replies > reply_cap:
            effective_replies = reply_cap + 0.35 * math.sqrt(effective_replies - reply_cap)

    effective_quotes = float(post.quote_count)
    if is_ratioed:
        quote_cap = max(post.like_count * 0.5, 10.0)
        if effective_quotes > quote_cap:
            effective_quotes = quote_cap + 0.35 * math.sqrt(effective_quotes - quote_cap)

    return round(
        post.like_count * WEIGHT_LIKE
        + effective_replies * WEIGHT_REPLY
        + post.retweet_count * WEIGHT_RETWEET
        + effective_quotes * WEIGHT_QUOTE
        + post.bookmark_count * WEIGHT_BOOKMARK,
        2,
    )


def _weighted_median(pairs: list[tuple[float, float]]) -> float:
    """Compute weighted median over (value, weight) pairs with positive weights."""
    valid = sorted(((v, w) for v, w in pairs if w > 0), key=lambda x: x[0])
    if not valid:
        return 0.0
    total_w = sum(w for _, w in valid)
    half = total_w / 2.0
    cum = 0.0
    for idx, (val, w) in enumerate(valid):
        cum += w
        if cum > half:
            return val
        if math.isclose(cum, half, rel_tol=1e-9) and idx + 1 < len(valid):
            return 0.5 * (val + valid[idx + 1][0])
    return valid[-1][0]


def _fit_power_law(
    observations: list[tuple[float, float, str]],
    *,
    prior_slope: float = PRIOR_POWER_LAW_ALPHA,
) -> tuple[float, float]:
    """Fit robust log-log model `y ≈ beta0 + beta1 * x` using per-author medians + Theil-Sen.

    Each observation is `(x = log(followers), y = log(metric + 1), author_id)`.
    Returns `(beta0, beta1)`.
    """
    if not observations:
        return 0.0, prior_slope

    by_author_y: dict[str, list[float]] = defaultdict(list)
    by_author_x: dict[str, float] = {}
    for x, y, aid in observations:
        by_author_y[aid].append(y)
        by_author_x[aid] = x

    author_points = sorted(
        ((by_author_x[aid], statistics.median(ys)) for aid, ys in by_author_y.items()),
        key=lambda p: p[0],
    )

    # Cap pairwise loop deterministically for large datasets.
    if len(author_points) > 120:
        step = len(author_points) / 120.0
        sampled_points = [author_points[int(i * step)] for i in range(120)]
    else:
        sampled_points = author_points

    slopes: list[float] = []
    valid_authors: set[int] = set()
    for i in range(len(sampled_points)):
        xi, yi = sampled_points[i]
        for j in range(i + 1, len(sampled_points)):
            xj, yj = sampled_points[j]
            dx = xj - xi
            if dx >= 0.25:
                slopes.append((yj - yi) / dx)
                valid_authors.add(i)
                valid_authors.add(j)

    k_authors = len(valid_authors)
    if slopes and k_authors >= 3:
        emp_slope = _clamp(statistics.median(slopes), MIN_POWER_LAW_ALPHA, MAX_POWER_LAW_ALPHA)
        shrink = (k_authors - 2) / ((k_authors - 2) + 6.0)
        beta1 = shrink * emp_slope + (1.0 - shrink) * prior_slope
    else:
        beta1 = prior_slope

    # Author-balanced median intercept so one prolific author cannot hijack the baseline.
    author_counts: dict[str, int] = defaultdict(int)
    for _, _, aid in observations:
        author_counts[aid] += 1

    residuals = [(y - beta1 * x, 1.0 / author_counts[aid]) for x, y, aid in observations]
    beta0 = _weighted_median(residuals)
    return beta0, beta1


def extract_features(
    item: PostWithAuthor,
    *,
    region: RegionProfile | None = None,
    annotation: SemanticAnnotation | None = None,
) -> StructuralFeatures:
    """Extract deterministic linguistic & structural features from a post."""
    post = item.post
    author = item.author

    normalized_text = post.text.replace("\r\n", "\n").replace("\r", "\n")
    text_no_urls = _URL_RE.sub("", normalized_text).strip()

    raw_lines = normalized_text.split("\n")
    cleaned_lines = [_URL_RE.sub("", ln).strip() for ln in raw_lines]
    non_empty_lines = [ln for ln in cleaned_lines if ln]

    # Visual breathing room: ratio of blank lines inside the body of the post.
    non_empty_indices = [i for i, ln in enumerate(cleaned_lines) if ln]
    blank_line_ratio = 0.0
    if len(non_empty_indices) >= 2:
        span_start, span_end = non_empty_indices[0], non_empty_indices[-1]
        span_len = span_end - span_start + 1
        blank_inside = span_len - len(non_empty_indices)
        blank_line_ratio = round(blank_inside / span_len, 3)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text_no_urls) if p.strip()]

    hook = non_empty_lines[0] if non_empty_lines else ""
    words = [w for w in text_no_urls.split() if w]
    hook_words = [w for w in hook.split() if w]

    list_lines = sum(1 for ln in non_empty_lines if _LIST_LINE_RE.match(ln))
    has_list_structure = list_lines >= 2

    hashtags = _HASHTAG_RE.findall(text_no_urls)
    mentions = _MENTION_RE.findall(text_no_urls)

    media_types_lower = [m.lower() for m in post.media_types]
    has_photo = any(m == "photo" for m in media_types_lower)
    has_video = any(m in ("video", "animated_gif") for m in media_types_lower)
    media_count = len(post.media_types) if post.media_types else (1 if post.has_media else 0)

    is_thread_root = bool(post.is_thread_root)
    if not is_thread_root and (
        _THREAD_ROOT_RE.search(hook)
        or _THREAD_ROOT_RE.search(text_no_urls)
        or ("🧵" in hook and ("hilo" in text_no_urls.lower() or "thread" in text_no_urls.lower()))
    ):
        is_thread_root = True

    likes_denom = max(post.like_count, 1)
    bookmark_to_like = round(post.bookmark_count / likes_denom, 4)
    reply_to_like = round(post.reply_count / likes_denom, 4)
    share_to_like = round((post.retweet_count + post.quote_count) / likes_denom, 4)

    hour_utc: int | None = None
    day_of_week: str | None = None
    created_dt = _parse_iso_utc(post.created_at)
    if created_dt is not None:
        hour_utc = created_dt.hour
        day_of_week = _DAY_NAMES[created_dt.weekday()]

    age_hours = compute_age_hours(post)
    is_immature = age_hours is not None and age_hours < MIN_MATURITY_HOURS

    region_match = classify_region_match(
        region=region,
        post_lang=post.lang,
        author_username=author.username,
        author_location=author.location,
        author_description=author.description,
    )

    has_cta_heur = bool(_CTA_WORD_RE.search(text_no_urls)) or any(
        emoji in text_no_urls for emoji in _CTA_EMOJIS
    )
    hook_starts_with_question = ("?" in hook) or hook.startswith("¿")
    contrarian_heur = bool(_CONTRARIAN_RE.search(hook))
    personal_heur = bool(_PERSONAL_RE.search(hook))
    bait_heur = detect_engagement_bait(text_no_urls)
    ratioed_metric = detect_ratioed(post)

    # When a cached LLM semantic annotation is present, it supersedes fragile keyword heuristics.
    if annotation is not None:
        annotation_source = "llm"
        hook_has_contrarian = annotation.is_contrarian
        hook_has_personal = annotation.is_personal_experience
        has_cta = annotation.has_cta
        is_engagement_bait = annotation.is_engagement_bait
        if annotation.is_rage_bait:
            is_ratioed = True
        elif ratioed_metric and reply_to_like < 2.5:
            # Trust LLM when reply ratio is borderline (e.g. genuine AMA / open question).
            is_ratioed = False
        else:
            is_ratioed = ratioed_metric
    else:
        annotation_source = "heuristic"
        hook_has_contrarian = contrarian_heur
        hook_has_personal = personal_heur
        has_cta = has_cta_heur
        is_engagement_bait = bait_heur
        is_ratioed = ratioed_metric

    return StructuralFeatures(
        char_count=len(text_no_urls),
        word_count=len(words),
        line_count=len(non_empty_lines),
        paragraph_count=len(paragraphs),
        hook_char_count=len(hook),
        hook_word_count=len(hook_words),
        hook_starts_with_number=bool(_STARTS_NUMBER_RE.match(hook)),
        hook_starts_with_question=hook_starts_with_question,
        hook_has_contrarian_cue=hook_has_contrarian,
        hook_has_personal_cue=hook_has_personal,
        hook_ends_with_colon=hook.endswith(":") or hook.endswith("👇") or hook.endswith("🧵"),
        has_list_structure=has_list_structure,
        has_numbers=bool(_NUMBER_RE.search(text_no_urls)),
        has_question=("?" in text_no_urls) or ("¿" in text_no_urls),
        ends_with_question=text_no_urls.endswith("?"),
        has_cta=has_cta,
        has_media=post.has_media,
        media_types=list(post.media_types),
        has_photo=has_photo,
        has_video=has_video,
        media_count=media_count,
        has_url=post.has_url or bool(_EXTERNAL_URL_RE.search(post.text)),
        is_long_form=len(text_no_urls) > 280,
        is_quote=post.is_quote,
        is_thread_root=is_thread_root,
        hashtag_count=len(hashtags),
        mention_count=len(mentions),
        has_hashtags=bool(hashtags),
        has_mentions=bool(mentions),
        blank_line_ratio=blank_line_ratio,
        is_engagement_bait=is_engagement_bait,
        is_ratioed=is_ratioed,
        age_hours=age_hours,
        is_immature=is_immature,
        author_verified=bool(author.verified_type and author.verified_type.lower() != "none"),
        bookmark_to_like_ratio=bookmark_to_like,
        reply_to_like_ratio=reply_to_like,
        share_to_like_ratio=share_to_like,
        hour_utc=hour_utc,
        day_of_week=day_of_week,
        region_match=region_match,
        annotation_source=annotation_source,
        hook_archetype=annotation.hook_archetype if annotation is not None else None,
        content_format=annotation.content_format if annotation is not None else None,
        specificity_level=annotation.specificity_level if annotation is not None else None,
        emotional_trigger=annotation.emotional_trigger if annotation is not None else None,
        has_concrete_proof=annotation.has_concrete_proof if annotation is not None else None,
        is_rage_bait_semantic=annotation.is_rage_bait if annotation is not None else None,
    )


def _classify_archetype(
    *,
    is_ratioed: bool,
    weighted_engagement: float,
    min_weighted: float,
    bk_smooth: float,
    share_smooth: float,
    reply_smooth: float,
    bk_prior: float,
    share_prior: float,
    reply_prior: float,
) -> OutlierArchetype:
    if is_ratioed:
        return "controversy"
    if weighted_engagement < min_weighted:
        return "low_signal"

    rel_bk = bk_smooth / max(bk_prior, 0.05)
    rel_share = share_smooth / max(share_prior, 0.05)
    rel_reply = reply_smooth / max(reply_prior, 0.05)

    best_name, best_val = max(
        (("saveable", rel_bk), ("shareable", rel_share), ("debate", rel_reply)),
        key=lambda x: x[1],
    )
    if best_val >= 1.35:
        return best_name  # type: ignore[return-value]
    return "balanced"


def score_dataset(
    dataset_id: int,
    items: list[PostWithAuthor],
    *,
    region: RegionProfile | None = None,
    outlier_threshold: float = 2.2,
    min_outlier_weighted_engagement: float = 20.0,
    author_history: dict[str, list[PostRecord]] | None = None,
    annotations: dict[str, SemanticAnnotation] | None = None,
) -> list[PostScoreRecord]:
    """Compute normalized outlier scores for every post in a dataset.

    Key statistical properties (all 100% local & deterministic):
    - Power-law follower normalization (robust log-log Theil-Sen with Bayesian prior shrinkage).
    - Post maturity normalization using `(fetched_at - created_at)`.
    - Impression integration (reach breakout + Empirical Bayes conversion resonance).
    - Rage-bait ('ratioed') reply/quote dampening & engagement-bait demotion.
    - Optional cached LLM semantic annotations overriding fragile keyword heuristics.
    - Leave-One-Out author baseline using full cached SQLite history + smooth Bayesian shrinkage.
    - Geometric combination of author & dataset ratios + MAD-based robust Z-score gating.
    """
    if not items:
        return []

    features_by_post: dict[str, StructuralFeatures] = {}
    weighted_by_post: dict[str, float] = {}
    effective_w_by_post: dict[str, float] = {}
    maturity_by_post: dict[str, float] = {}
    adjusted_w_by_post: dict[str, float] = {}
    rate_by_post: dict[str, float] = {}

    for item in items:
        post = item.post
        ann = annotations.get(post.id) if annotations else None
        feats = extract_features(item, region=region, annotation=ann)
        w = compute_weighted_engagement(post)
        w_eff = compute_effective_weighted_engagement(post, is_ratioed_override=feats.is_ratioed)
        maturity = compute_maturity_factor(feats.age_hours)
        w_adj = w_eff / maturity
        follower_floor = max(item.author.followers_count, MIN_FOLLOWER_FLOOR)
        rate = (w_adj / follower_floor) * 1000.0

        features_by_post[post.id] = feats
        weighted_by_post[post.id] = w
        effective_w_by_post[post.id] = w_eff
        maturity_by_post[post.id] = maturity
        adjusted_w_by_post[post.id] = w_adj
        rate_by_post[post.id] = rate

    # Build clean reference pool: exclude immature posts and regional mismatches when possible.
    mature_items = [it for it in items if not features_by_post[it.post.id].is_immature]
    ref_items = mature_items if len(mature_items) >= 5 else items
    if region is not None:
        in_region = [
            it for it in ref_items if features_by_post[it.post.id].region_match != "mismatch"
        ]
        if len(in_region) >= 5:
            ref_items = in_region

    # 1. Power-law follower normalization on maturity-adjusted effective engagement.
    power_obs = [
        (
            math.log(max(it.author.followers_count, MIN_FOLLOWER_FLOOR)),
            math.log(adjusted_w_by_post[it.post.id] + 1.0),
            it.author.id,
        )
        for it in ref_items
    ]
    beta0_eng, beta1_eng = _fit_power_law(power_obs)

    # 2. Optional impression model (reach breakout + conversion resonance).
    imp_ref_items = [it for it in ref_items if it.post.impression_count >= 50]
    has_impression_model = len(imp_ref_items) >= 5
    beta0_imp = 0.0
    beta1_imp = PRIOR_POWER_LAW_ALPHA
    prior_conversion = 0.01

    if has_impression_model:
        imp_obs = [
            (
                math.log(max(it.author.followers_count, MIN_FOLLOWER_FLOOR)),
                math.log((it.post.impression_count / maturity_by_post[it.post.id]) + 1.0),
                it.author.id,
            )
            for it in imp_ref_items
        ]
        beta0_imp, beta1_imp = _fit_power_law(imp_obs)
        conv_samples = [
            effective_w_by_post[it.post.id] / it.post.impression_count for it in imp_ref_items
        ]
        prior_conversion = max(statistics.median(conv_samples), 1e-4)

    # 3. Empirical Bayes ratio priors across posts with meaningful likes.
    ratio_ref = [it for it in ref_items if it.post.like_count >= 10]
    if len(ratio_ref) >= 3:
        bk_prior = max(
            statistics.median(
                features_by_post[it.post.id].bookmark_to_like_ratio for it in ratio_ref
            ),
            0.05,
        )
        share_prior = max(
            statistics.median(features_by_post[it.post.id].share_to_like_ratio for it in ratio_ref),
            0.05,
        )
        reply_prior = max(
            statistics.median(features_by_post[it.post.id].reply_to_like_ratio for it in ratio_ref),
            0.05,
        )
    else:
        bk_prior, share_prior, reply_prior = 0.15, 0.15, 0.10

    # 4. Build per-author post pools (current dataset + optional cached SQLite history).
    # Each entry is (post_id, w_adj, is_immature).
    author_pools: dict[str, dict[str, tuple[float, bool]]] = defaultdict(dict)
    for item in items:
        pid = item.post.id
        author_pools[item.author.id][pid] = (
            adjusted_w_by_post[pid],
            features_by_post[pid].is_immature,
        )
    if author_history:
        for author_id, hist_posts in author_history.items():
            pool = author_pools[author_id]
            for hp in hist_posts:
                if hp.is_retweet or hp.id in pool:
                    continue
                hp_age = compute_age_hours(hp)
                hp_immature = hp_age is not None and hp_age < MIN_MATURITY_HOURS
                hp_mat = compute_maturity_factor(hp_age)
                hp_w_adj = compute_effective_weighted_engagement(hp) / hp_mat
                pool[hp.id] = (hp_w_adj, hp_immature)

    # Dynamic minimum weighted engagement floor so small demo/niche sets work sensibly.
    ref_weighted = sorted(weighted_by_post[it.post.id] for it in ref_items)
    median_weighted = statistics.median(ref_weighted) if ref_weighted else 0.0
    effective_min_weighted = min(min_outlier_weighted_engagement, max(median_weighted * 1.5, 5.0))

    # 5. First pass: compute raw outlier scores & diagnostics per post.
    intermediate: list[dict[str, Any]] = []
    for item in items:
        post = item.post
        feats = features_by_post[post.id]
        w = weighted_by_post[post.id]
        w_eff = effective_w_by_post[post.id]
        maturity = maturity_by_post[post.id]
        w_adj = adjusted_w_by_post[post.id]
        rate = rate_by_post[post.id]

        # Power-law expected engagement.
        log_f = math.log(max(item.author.followers_count, MIN_FOLLOWER_FLOOR))
        expected_w = max(math.exp(beta0_eng + beta1_eng * log_f) - 1.0, 1.0)
        dataset_ratio = (w_adj + 1.0) / (expected_w + 1.0)

        # Leave-One-Out author baseline with smooth Empirical Bayes shrinkage.
        pool = author_pools.get(item.author.id, {})
        other_mature = [val for pid, (val, imm) in pool.items() if pid != post.id and not imm]
        if len(other_mature) < MIN_AUTHOR_OTHER_POSTS:
            other_all = [val for pid, (val, _) in pool.items() if pid != post.id]
            other_vals = other_all
        else:
            other_vals = other_mature

        author_sample_size = len(other_vals)
        author_med: float | None = None
        author_ratio: float | None = None
        author_weight = 0.0

        if author_sample_size >= MIN_AUTHOR_OTHER_POSTS:
            author_med = max(statistics.median(other_vals), 1.0)
            author_ratio = (w_adj + 1.0) / (author_med + 1.0)
            author_weight = min(
                author_sample_size / (author_sample_size + AUTHOR_SHRINKAGE_K),
                MAX_AUTHOR_WEIGHT,
            )
            # Geometric mean requires both signals to corroborate instead of arithmetic blow-ups.
            base_score = (max(author_ratio, 1e-4) ** author_weight) * (
                max(dataset_ratio, 1e-4) ** (1.0 - author_weight)
            )
        else:
            base_score = dataset_ratio

        # Empirical Bayes smoothed quality ratios.
        bk_smooth = (post.bookmark_count + RATIO_SMOOTHING_LIKES * bk_prior) / (
            post.like_count + RATIO_SMOOTHING_LIKES
        )
        share_smooth = (
            post.retweet_count + post.quote_count + RATIO_SMOOTHING_LIKES * share_prior
        ) / (post.like_count + RATIO_SMOOTHING_LIKES)
        reply_smooth = (post.reply_count + RATIO_SMOOTHING_LIKES * reply_prior) / (
            post.like_count + RATIO_SMOOTHING_LIKES
        )

        updated_features = feats.model_copy(
            update={
                "bookmark_to_like_smoothed": round(bk_smooth, 4),
                "share_to_like_smoothed": round(share_smooth, 4),
                "reply_to_like_smoothed": round(reply_smooth, 4),
            }
        )

        # Impression reach & resonance modifier.
        impression_rate: float | None = None
        reach_multiplier: float | None = None
        conversion_ratio: float | None = None
        resonance_mod = 1.0

        if post.impression_count > 0:
            impression_rate = round((w / post.impression_count) * 100.0, 4)

        if has_impression_model and post.impression_count >= 50:
            imp_adj = post.impression_count / maturity
            expected_imp = max(math.exp(beta0_imp + beta1_imp * log_f) - 1.0, 50.0)
            reach_multiplier = round((imp_adj + 10.0) / (expected_imp + 10.0), 3)

            smoothed_conv = (w_eff + IMPRESSION_PRIOR_COUNT * prior_conversion) / (
                post.impression_count + IMPRESSION_PRIOR_COUNT
            )
            conversion_ratio = round(smoothed_conv / prior_conversion, 3)
            resonance_mod = _clamp(conversion_ratio**0.35, 0.65, 1.35)

        # Modest bonus (max +15%) ONLY for saveability/shareability exceeding dataset priors
        # (avoids heavy double-counting since bookmarks & shares already carry higher weights).
        quality_bonus = 0.0
        if post.like_count >= 5 and not updated_features.is_ratioed:
            bk_excess = max(0.0, bk_smooth - bk_prior)
            share_excess = max(0.0, share_smooth - share_prior)
            quality_bonus += min(bk_excess * 0.30, 0.10)
            quality_bonus += min(share_excess * 0.25, 0.05)

        score = base_score * resonance_mod * (1.0 + quality_bonus)

        # Penalize artificial engagement bait and ratioed rage-bait.
        if updated_features.is_engagement_bait:
            score *= 0.55
        if updated_features.is_ratioed:
            score *= 0.65

        # Conservative shrinkage for very fresh (<2h) posts with modest raw volume.
        if (
            updated_features.is_immature
            and updated_features.age_hours is not None
            and w_eff < effective_min_weighted * 1.5
        ):
            age_conf = _clamp(updated_features.age_hours / MIN_MATURITY_HOURS, 0.15, 1.0)
            score = 1.0 + (score - 1.0) * age_conf

        outlier_score = round(max(score, 0.0), 3)
        archetype = _classify_archetype(
            is_ratioed=updated_features.is_ratioed,
            weighted_engagement=w,
            min_weighted=effective_min_weighted,
            bk_smooth=bk_smooth,
            share_smooth=share_smooth,
            reply_smooth=reply_smooth,
            bk_prior=bk_prior,
            share_prior=share_prior,
            reply_prior=reply_prior,
        )

        intermediate.append(
            {
                "item": item,
                "post": post,
                "features": updated_features,
                "w": w,
                "w_eff": w_eff,
                "rate": rate,
                "maturity": maturity,
                "impression_rate": impression_rate,
                "reach_multiplier": reach_multiplier,
                "conversion_ratio": conversion_ratio,
                "author_med": author_med,
                "author_ratio": author_ratio,
                "author_weight": round(author_weight, 3),
                "author_sample_size": author_sample_size,
                "dataset_ratio": dataset_ratio,
                "outlier_score": outlier_score,
                "archetype": archetype,
            }
        )

    # 6. Second pass: compute MAD-based robust Z-score on log(outlier_score) for adaptive tiering.
    ref_ids = {it.post.id for it in ref_items}
    ref_author_counts: dict[str, int] = defaultdict(int)
    for row in intermediate:
        if row["post"].id in ref_ids:
            ref_author_counts[row["item"].author.id] += 1

    log_scores_weighted = [
        (
            math.log(max(row["outlier_score"], 1e-4)),
            1.0 / ref_author_counts[row["item"].author.id],
        )
        for row in intermediate
        if row["post"].id in ref_ids
    ]
    med_log_score = _weighted_median(log_scores_weighted)
    mad_log_score = _weighted_median(
        [(abs(v - med_log_score), wt) for v, wt in log_scores_weighted]
    )
    robust_sigma = max(1.4826 * mad_log_score, 0.25)

    results: list[PostScoreRecord] = []
    for row in intermediate:
        log_s = math.log(max(row["outlier_score"], 1e-4))
        robust_z = round((log_s - med_log_score) / robust_sigma, 3)

        tier = _assign_tier(
            outlier_score=row["outlier_score"],
            weighted_engagement=row["w"],
            robust_z=robust_z,
            outlier_threshold=outlier_threshold,
            min_weighted=effective_min_weighted,
            is_engagement_bait=row["features"].is_engagement_bait,
            is_ratioed=row["features"].is_ratioed,
        )

        results.append(
            PostScoreRecord(
                dataset_id=dataset_id,
                post_id=row["post"].id,
                weighted_engagement=row["w"],
                effective_weighted_engagement=row["w_eff"],
                engagement_rate=round(row["rate"], 4),
                impression_engagement_rate=row["impression_rate"],
                reach_multiplier=row["reach_multiplier"],
                impression_conversion_ratio=row["conversion_ratio"],
                maturity_factor=row["maturity"],
                author_median_engagement=(
                    round(row["author_med"], 2) if row["author_med"] is not None else None
                ),
                author_outlier_ratio=(
                    round(row["author_ratio"], 3) if row["author_ratio"] is not None else None
                ),
                author_weight=row["author_weight"],
                author_sample_size=row["author_sample_size"],
                dataset_outlier_ratio=round(row["dataset_ratio"], 3),
                robust_z_score=robust_z,
                outlier_score=row["outlier_score"],
                tier=tier,
                archetype=row["archetype"],
                features=row["features"],
            )
        )

    results.sort(key=lambda r: (r.outlier_score, r.weighted_engagement), reverse=True)
    return results


def _assign_tier(
    *,
    outlier_score: float,
    weighted_engagement: float,
    robust_z: float,
    outlier_threshold: float,
    min_weighted: float,
    is_engagement_bait: bool = False,
    is_ratioed: bool = False,
) -> Tier:
    # Engagement bait and ratioed rage-bait are capped below 'outlier' so they don't pollute lifts.
    if (
        not is_engagement_bait
        and not is_ratioed
        and outlier_score >= outlier_threshold
        and weighted_engagement >= min_weighted
        and (robust_z >= 1.5 or outlier_score >= outlier_threshold * 1.5)
    ):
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


def _author_weighted_pct(items: list[ScoredPost], predicate: Any) -> float:
    """Compute trait prevalence where every author contributes equal total weight."""
    if not items:
        return 0.0
    by_author: dict[str, list[ScoredPost]] = defaultdict(list)
    for item in items:
        by_author[item.author.id].append(item)
    author_rates = [
        sum(1 for post in posts if predicate(post)) / len(posts) for posts in by_author.values()
    ]
    return round(100.0 * (sum(author_rates) / len(author_rates)), 1)


def _med(items: list[ScoredPost], getter: Any) -> float:
    if not items:
        return 0.0
    return round(float(statistics.median(getter(x) for x in items)), 2)


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's test p-value for a 2x2 table [[a, b], [c, d]]."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0 or r1 == 0 or r2 == 0 or c1 == 0 or c1 == n:
        return 1.0

    log_denom = _log_comb(n, c1)
    log_p_obs = _log_comb(r1, a) + _log_comb(r2, c) - log_denom
    p_obs = math.exp(log_p_obs)

    k_min = max(0, c1 - r2)
    k_max = min(r1, c1)
    p_sum = 0.0
    cutoff = p_obs * (1.0 + 1e-12)
    for k in range(k_min, k_max + 1):
        p_k = math.exp(_log_comb(r1, k) + _log_comb(r2, c1 - k) - log_denom)
        if p_k <= cutoff:
            p_sum += p_k
    return round(_clamp(p_sum, 0.0, 1.0), 4)


def benjamini_hochberg_adjust(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values for multiple hypothesis tests."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        raw_q = p_values[idx] * m / rank
        running_min = min(running_min, raw_q)
        adjusted[idx] = round(_clamp(running_min, 0.0, 1.0), 4)
    return adjusted


def _compute_within_author_delta(
    scored: list[ScoredPost],
    predicate: Any,
) -> tuple[float | None, int]:
    """Compare each author's winners (outlier/above_avg) vs that author's baseline/below_avg."""
    by_author: dict[str, list[ScoredPost]] = defaultdict(list)
    for s in scored:
        if s.score.features.is_immature:
            continue
        by_author[s.author.id].append(s)

    deltas: list[float] = []
    for posts in by_author.values():
        winners = [p for p in posts if p.score.tier == "outlier"]
        if not winners:
            winners = [p for p in posts if p.score.tier == "above_avg"]
        losers = [p for p in posts if p.score.tier in ("baseline", "below_avg")]
        if winners and losers:
            w_rate = sum(1 for p in winners if predicate(p)) / len(winners)
            l_rate = sum(1 for p in losers if predicate(p)) / len(losers)
            deltas.append((w_rate - l_rate) * 100.0)

    if not deltas:
        return None, 0
    return round(sum(deltas) / len(deltas), 1), len(deltas)


def compute_comparative_stats(scored: list[ScoredPost]) -> dict[str, Any]:
    """Compare structural traits of `outlier` posts against `baseline` + `below_avg` posts.

    Includes:
    - Exclusion of immature (<2h) posts from baseline contrast.
    - Exact two-sided Fisher p-values + Benjamini-Hochberg FDR q-values & confidence grading.
    - Author-weighted deltas (anti-pseudoreplication) & within-author paired deltas.
    - Archetype breakdown & author diversity diagnostics.
    """
    immature_excluded = sum(1 for s in scored if s.score.features.is_immature)

    # Filter regional mismatches out of comparative pool only if enough non-mismatch posts remain.
    non_mismatch = [s for s in scored if s.score.features.region_match != "mismatch"]
    analysis_pool = non_mismatch if len(non_mismatch) >= 5 else scored

    outliers = [s for s in analysis_pool if s.score.tier == "outlier"]
    baseline = [
        s
        for s in analysis_pool
        if s.score.tier in ("baseline", "below_avg") and not s.score.features.is_immature
    ]
    if not baseline:
        baseline = [s for s in analysis_pool if s.score.tier in ("baseline", "below_avg")]

    # Fallback if dataset is small and has no strict outliers yet: compare top 20% vs rest.
    used_top_quantile_fallback = False
    if not outliers and len(analysis_pool) >= 5:
        cutoff = max(1, len(analysis_pool) // 5)
        outliers = analysis_pool[:cutoff]
        baseline = [s for s in analysis_pool[cutoff:] if not s.score.features.is_immature]
        if not baseline:
            baseline = analysis_pool[cutoff:]
        used_top_quantile_fallback = True

    _HEURISTIC_KEYS = {
        "hook_has_contrarian_cue",
        "hook_has_personal_cue",
        "has_cta",
        "is_engagement_bait",
    }

    llm_annotated_total = sum(1 for s in scored if s.score.features.annotation_source == "llm")
    ann_outliers = [s for s in outliers if s.score.features.annotation_source == "llm"]
    ann_baseline = [s for s in baseline if s.score.features.annotation_source == "llm"]
    ann_pool = [s for s in analysis_pool if s.score.features.annotation_source == "llm"]

    total_compared = len(outliers) + len(baseline)
    ann_compared = len(ann_outliers) + len(ann_baseline)
    if ann_compared == 0:
        cue_source = "heuristic"
    elif ann_compared == total_compared:
        cue_source = "llm"
    else:
        cue_source = "hybrid"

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
        ("has_media", "Includes media (any)", lambda s: s.score.features.has_media),
        ("has_photo", "Includes photo", lambda s: s.score.features.has_photo),
        ("has_video", "Includes video / GIF", lambda s: s.score.features.has_video),
        ("has_url", "Includes external URL", lambda s: s.score.features.has_url),
        ("has_cta", "Includes CTA / thread cue", lambda s: s.score.features.has_cta),
        ("ends_with_question", "Ends with question", lambda s: s.score.features.ends_with_question),
        ("is_quote", "Quote-post", lambda s: s.score.features.is_quote),
        ("is_thread_root", "Thread opener", lambda s: s.score.features.is_thread_root),
        ("has_hashtags", "Includes #hashtags", lambda s: s.score.features.has_hashtags),
        ("has_mentions", "Includes @mentions", lambda s: s.score.features.has_mentions),
        (
            "author_verified",
            "Verified / Premium author",
            lambda s: s.score.features.author_verified,
        ),
        (
            "is_engagement_bait",
            "Engagement-bait / giveaway cue",
            lambda s: s.score.features.is_engagement_bait,
        ),
    ]

    paired_authors_max = 0

    def _compute_trait_row(
        key: str,
        label: str,
        pred: Any,
        out_group: list[ScoredPost],
        base_group: list[ScoredPost],
        pair_pool: list[ScoredPost],
        source: str,
    ) -> dict[str, Any]:
        nonlocal paired_authors_max
        a = sum(1 for x in out_group if pred(x))
        b = len(out_group) - a
        c = sum(1 for x in base_group if pred(x))
        d = len(base_group) - c

        out_pct = _pct(out_group, pred)
        base_pct = _pct(base_group, pred)
        delta_pp = round(out_pct - base_pct, 1)

        out_aw_pct = _author_weighted_pct(out_group, pred)
        base_aw_pct = _author_weighted_pct(base_group, pred)
        author_weighted_delta_pp = round(out_aw_pct - base_aw_pct, 1)

        within_delta_pp, paired_n = _compute_within_author_delta(pair_pool, pred)
        paired_authors_max = max(paired_authors_max, paired_n)

        p_val = fisher_exact_two_sided(a, b, c, d)
        odds_ratio = round(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)), 2)
        total_n = a + b + c + d
        is_testable = 0 < (a + c) < total_n and len(out_group) > 0 and len(base_group) > 0

        return {
            "key": key,
            "label": label,
            "source": source,
            "outlier_pct": out_pct,
            "baseline_pct": base_pct,
            "delta_pp": delta_pp,
            "author_weighted_delta_pp": author_weighted_delta_pp,
            "within_author_delta_pp": within_delta_pp,
            "p_value": p_val,
            "q_value": 1.0,
            "odds_ratio": odds_ratio,
            "confidence": "low",
            "effect_score": 0.0,
            "_n_out": len(out_group),
            "_n_base": len(base_group),
            "_is_testable": is_testable,
        }

    trait_lifts: list[dict[str, Any]] = []
    for key, label, pred in bool_traits:
        src = cue_source if key in _HEURISTIC_KEYS else "structural"
        trait_lifts.append(
            _compute_trait_row(key, label, pred, outliers, baseline, analysis_pool, src)
        )

    # Add pure LLM semantic lifts whenever enough annotated posts exist on both sides.
    if len(ann_outliers) >= 3 and len(ann_baseline) >= 3:
        semantic_traits = [
            (
                "semantic_high_specificity",
                "High specificity (LLM)",
                lambda s: s.score.features.specificity_level == "high",
            ),
            (
                "semantic_concrete_proof",
                "Backed by concrete proof (LLM)",
                lambda s: bool(s.score.features.has_concrete_proof),
            ),
            (
                "semantic_hook_contrarian",
                "Hook archetype: contrarian (LLM)",
                lambda s: s.score.features.hook_archetype == "contrarian",
            ),
            (
                "semantic_hook_personal",
                "Hook archetype: personal story (LLM)",
                lambda s: s.score.features.hook_archetype == "personal_story",
            ),
            (
                "semantic_hook_data_claim",
                "Hook archetype: data claim (LLM)",
                lambda s: s.score.features.hook_archetype == "data_claim",
            ),
            (
                "semantic_format_structured",
                "Format: framework / checklist / teardown (LLM)",
                lambda s: s.score.features.content_format in ("framework", "checklist", "teardown"),
            ),
            (
                "semantic_format_announcement",
                "Format: announcement / news-style (LLM)",
                lambda s: s.score.features.content_format == "announcement",
            ),
            (
                "semantic_trigger_utility",
                "Emotional trigger: utility (LLM)",
                lambda s: s.score.features.emotional_trigger == "utility",
            ),
            (
                "semantic_trigger_curiosity",
                "Emotional trigger: curiosity (LLM)",
                lambda s: s.score.features.emotional_trigger == "curiosity",
            ),
            (
                "semantic_rage_bait",
                "Semantic rage-bait (LLM)",
                lambda s: bool(s.score.features.is_rage_bait_semantic),
            ),
        ]
        for key, label, pred in semantic_traits:
            trait_lifts.append(
                _compute_trait_row(key, label, pred, ann_outliers, ann_baseline, ann_pool, "llm")
            )

    # Apply Benjamini-Hochberg FDR adjustment across testable (non-constant) traits only.
    # Constant traits (0% vs 0% or 100% vs 100%) cannot vary and should not inflate BH m.
    testable_indices = [idx for idx, t in enumerate(trait_lifts) if t["_is_testable"]]
    testable_q = benjamini_hochberg_adjust(
        [float(trait_lifts[idx]["p_value"]) for idx in testable_indices]
    )
    q_by_index = dict(zip(testable_indices, testable_q, strict=True))

    for idx, trait in enumerate(trait_lifts):
        n_out = int(trait.pop("_n_out"))
        n_base = int(trait.pop("_n_base"))
        trait.pop("_is_testable")
        q_val = q_by_index.get(idx, 1.0)
        trait["q_value"] = q_val

        if q_val < 0.05 and n_out >= 5 and n_base >= 5:
            confidence = "high"
        elif q_val < 0.20 and n_out >= 3 and n_base >= 3:
            confidence = "medium"
        else:
            confidence = "low"

        effective_delta = 0.5 * abs(float(trait["delta_pp"])) + 0.5 * abs(
            float(trait["author_weighted_delta_pp"])
        )
        trait["confidence"] = confidence
        trait["effect_score"] = round(effective_delta * (1.0 - q_val), 2)

    trait_lifts.sort(key=lambda t: (t["effect_score"], abs(t["delta_pp"])), reverse=True)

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
            "metric": "Median blank-line ratio",
            "outlier": _med(outliers, lambda s: s.score.features.blank_line_ratio),
            "baseline": _med(baseline, lambda s: s.score.features.blank_line_ratio),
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

    archetype_breakdown: dict[str, int] = defaultdict(int)
    for s in outliers:
        archetype_breakdown[s.score.archetype] += 1

    return {
        "total_posts": len(scored),
        "tier_counts": {
            "outlier": sum(1 for s in scored if s.score.tier == "outlier"),
            "above_avg": sum(1 for s in scored if s.score.tier == "above_avg"),
            "baseline": sum(1 for s in scored if s.score.tier == "baseline"),
            "below_avg": sum(1 for s in scored if s.score.tier == "below_avg"),
        },
        "used_top_quantile_fallback": used_top_quantile_fallback,
        "outlier_sample_size": len(outliers),
        "baseline_sample_size": len(baseline),
        "unique_outlier_authors": len({s.author.id for s in outliers}),
        "unique_baseline_authors": len({s.author.id for s in baseline}),
        "within_author_paired_authors": paired_authors_max,
        "immature_excluded_count": immature_excluded,
        "annotation_coverage": {
            "llm_annotated_posts": llm_annotated_total,
            "total_posts": len(scored),
            "coverage_pct": (
                round(100.0 * llm_annotated_total / len(scored), 1) if scored else 0.0
            ),
        },
        "archetype_breakdown": dict(archetype_breakdown),
        "numeric_comparisons": numeric_comparisons,
        "trait_lifts": trait_lifts,
        "region_breakdown": dict(region_breakdown),
    }
