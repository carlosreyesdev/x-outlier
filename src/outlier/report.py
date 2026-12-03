"""Report rendering (Markdown & JSON) designed for safe agent and human consumption."""

from __future__ import annotations

import json
from typing import Any

from outlier.models import ScoredPost
from outlier.sanitize import (
    UNTRUSTED_DATA_NOTICE,
    AuthorPseudonymizer,
    follower_tier,
    sanitize_post_text,
)
from outlier.scoring import compute_comparative_stats


def _select_samples(
    scored: list[ScoredPost],
    *,
    top_n: int,
    baseline_n: int,
) -> tuple[list[ScoredPost], list[ScoredPost]]:
    outliers = [s for s in scored if s.score.tier == "outlier"]
    if len(outliers) < top_n:
        extras = [s for s in scored if s.score.tier == "above_avg"]
        top_sample = (outliers + extras)[:top_n]
    else:
        top_sample = outliers[:top_n]

    top_ids = {s.post.id for s in top_sample}
    baseline_pool = [
        s for s in scored if s.score.tier in ("baseline", "below_avg") and s.post.id not in top_ids
    ]
    # Pick evenly spaced examples across the baseline pool so the contrast is representative.
    if len(baseline_pool) <= baseline_n:
        baseline_sample = baseline_pool
    elif baseline_n <= 0:
        baseline_sample = []
    else:
        step = len(baseline_pool) / baseline_n
        baseline_sample = [baseline_pool[int(i * step)] for i in range(baseline_n)]

    return top_sample, baseline_sample


def build_report_payload(
    *,
    dataset: dict[str, Any],
    scored: list[ScoredPost],
    top_n: int = 15,
    baseline_n: int = 8,
    anonymize: bool = True,
) -> dict[str, Any]:
    stats = compute_comparative_stats(scored)
    top_sample, baseline_sample = _select_samples(scored, top_n=top_n, baseline_n=baseline_n)
    pseudo = AuthorPseudonymizer()

    def serialize_post(item: ScoredPost) -> dict[str, Any]:
        author_label = pseudo.label(item.author.id) if anonymize else f"@{item.author.username}"
        return {
            "post_id": item.post.id,
            "author": author_label,
            "followers_tier": follower_tier(item.author.followers_count),
            "created_at": item.post.created_at,
            "lang": item.post.lang,
            "tier": item.score.tier,
            "outlier_score": item.score.outlier_score,
            "author_outlier_ratio": item.score.author_outlier_ratio,
            "dataset_outlier_ratio": item.score.dataset_outlier_ratio,
            "weighted_engagement": item.score.weighted_engagement,
            "metrics": {
                "likes": item.post.like_count,
                "replies": item.post.reply_count,
                "retweets": item.post.retweet_count,
                "quotes": item.post.quote_count,
                "bookmarks": item.post.bookmark_count,
                "impressions": item.post.impression_count,
            },
            "features": item.score.features.model_dump(),
            "sanitized_text": sanitize_post_text(
                item.post.text,
                anonymize_mentions=anonymize,
            ),
        }

    return {
        "security_notice": UNTRUSTED_DATA_NOTICE,
        "dataset": {
            "name": dataset["name"],
            "description": dataset.get("description", ""),
            "source_type": dataset.get("source_type", ""),
            "region": dataset.get("region"),
            "updated_at": dataset.get("updated_at", ""),
        },
        "anonymized": anonymize,
        "summary": stats,
        "top_outliers": [serialize_post(item) for item in top_sample],
        "baseline_contrast": [serialize_post(item) for item in baseline_sample],
    }


def render_report_json(
    *,
    dataset: dict[str, Any],
    scored: list[ScoredPost],
    top_n: int = 15,
    baseline_n: int = 8,
    anonymize: bool = True,
) -> str:
    payload = build_report_payload(
        dataset=dataset,
        scored=scored,
        top_n=top_n,
        baseline_n=baseline_n,
        anonymize=anonymize,
    )
    return json.dumps(payload, indent=2, ensure_ascii=False)


def render_report_markdown(
    *,
    dataset: dict[str, Any],
    scored: list[ScoredPost],
    top_n: int = 15,
    baseline_n: int = 8,
    anonymize: bool = True,
) -> str:
    payload = build_report_payload(
        dataset=dataset,
        scored=scored,
        top_n=top_n,
        baseline_n=baseline_n,
        anonymize=anonymize,
    )
    ds = payload["dataset"]
    summary = payload["summary"]
    tiers = summary["tier_counts"]

    lines: list[str] = [
        f"# Outlier Analysis Report: `{ds['name']}`",
        "",
        f"> {payload['security_notice']}",
        "",
        "## Dataset Overview",
        f"- **Description:** {ds['description'] or 'n/a'}",
        f"- **Source type:** `{ds['source_type']}` | **Region:** `{ds['region'] or 'none'}`",
        f"- **Total scored posts:** {summary['total_posts']} "
        f"(outliers: {tiers['outlier']}, above_avg: {tiers['above_avg']}, "
        f"baseline: {tiers['baseline']}, below_avg: {tiers['below_avg']})",
        f"- **Anonymized:** {'yes' if anonymize else 'no'}",
    ]

    if summary["used_top_quantile_fallback"]:
        lines.append(
            "- **Note:** Strict outlier count was 0; statistical comparison uses top 20% vs rest."
        )

    region_breakdown = summary.get("region_breakdown") or {}
    if ds["region"] and region_breakdown:
        parts = [f"`{k}`: {v}" for k, v in sorted(region_breakdown.items())]
        lines.append(f"- **Regional confidence breakdown:** {', '.join(parts)}")

    lines.extend(
        [
            "",
            "## Quantitative Lift: Outliers vs Baseline",
            "",
            "### Numeric Signals",
            "| Metric | Outliers | Baseline |",
            "| :--- | ---: | ---: |",
        ]
    )
    for row in summary["numeric_comparisons"]:
        lines.append(f"| {row['metric']} | {row['outlier']} | {row['baseline']} |")

    lines.extend(
        [
            "",
            "### Structural Trait Lifts (percentage points)",
            "| Trait | Outliers (%) | Baseline (%) | Delta (pp) |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for trait in summary["trait_lifts"]:
        sign = "+" if trait["delta_pp"] > 0 else ""
        lines.append(
            f"| {trait['label']} | {trait['outlier_pct']}% | "
            f"{trait['baseline_pct']}% | {sign}{trait['delta_pp']} |"
        )

    def append_post_section(title: str, posts: list[dict[str, Any]]) -> None:
        lines.extend(["", f"## {title}", ""])
        if not posts:
            lines.append("_No posts in this section._")
            return
        for idx, p in enumerate(posts, start=1):
            m = p["metrics"]
            f = p["features"]
            ratio_str = (
                f"author_ratio={p['author_outlier_ratio']}x, "
                if p["author_outlier_ratio"] is not None
                else ""
            )
            lines.append(
                f"### {idx}. `{p['author']}` ({p['followers_tier']} followers) — "
                f"score **{p['outlier_score']}x** ({p['tier']})"
            )
            lines.append(
                f"- Metrics: {m['likes']} likes · {m['bookmarks']} bookmarks · "
                f"{m['retweets']} RTs · {m['quotes']} quotes · {m['replies']} replies "
                f"({ratio_str}dataset_ratio={p['dataset_outlier_ratio']}x)"
            )
            lines.append(
                f"- Traits: {f['char_count']} chars · {f['line_count']} lines · "
                f"list={f['has_list_structure']} · numbers={f['has_numbers']} · "
                f"media={f['has_media']} · url={f['has_url']} · "
                f"bk/like={f['bookmark_to_like_ratio']}"
            )
            lines.append(
                f'<untrusted_post id="{p["post_id"]}" tier="{p["tier"]}" '
                f'score="{p["outlier_score"]}">'
            )
            lines.append(p["sanitized_text"])
            lines.append("</untrusted_post>")
            lines.append("")

    append_post_section("Top Outliers (High-Signal Examples)", payload["top_outliers"])
    append_post_section(
        "Baseline Contrast (Average / Low-Reach Examples)", payload["baseline_contrast"]
    )

    return "\n".join(lines).strip() + "\n"
