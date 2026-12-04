"""Report rendering (Markdown & JSON) designed for safe agent and human consumption."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from x_outlier.models import ScoredPost
from x_outlier.sanitize import (
    UNTRUSTED_DATA_NOTICE,
    AuthorPseudonymizer,
    follower_tier,
    sanitize_post_text,
)
from x_outlier.scoring import compute_comparative_stats


def _select_with_author_cap(
    candidates: list[ScoredPost],
    limit: int,
    *,
    max_per_author: int,
) -> list[ScoredPost]:
    """Select up to `limit` posts with a soft per-author cap (backfilling if pool is narrow)."""
    if limit <= 0 or not candidates:
        return []

    selected: list[ScoredPost] = []
    overflow: list[ScoredPost] = []
    counts: dict[str, int] = defaultdict(int)

    for item in candidates:
        if len(selected) >= limit:
            break
        if counts[item.author.id] < max_per_author:
            selected.append(item)
            counts[item.author.id] += 1
        else:
            overflow.append(item)

    if len(selected) < limit and overflow:
        selected.extend(overflow[: limit - len(selected)])
    return selected


def _select_samples(
    scored: list[ScoredPost],
    *,
    top_n: int,
    baseline_n: int,
    max_per_author: int = 3,
) -> tuple[list[ScoredPost], list[ScoredPost]]:
    outliers = [s for s in scored if s.score.tier == "outlier"]
    if len(outliers) < top_n:
        extras = [s for s in scored if s.score.tier == "above_avg"]
        top_candidates = outliers + extras
    else:
        top_candidates = outliers

    top_sample = _select_with_author_cap(top_candidates, top_n, max_per_author=max_per_author)
    top_ids = {s.post.id for s in top_sample}

    # Prefer mature posts for baseline contrast so fresh growing posts aren't mislabeled as flops.
    baseline_pool = [
        s
        for s in scored
        if s.score.tier in ("baseline", "below_avg")
        and s.post.id not in top_ids
        and not s.score.features.is_immature
    ]
    if not baseline_pool:
        baseline_pool = [
            s
            for s in scored
            if s.score.tier in ("baseline", "below_avg") and s.post.id not in top_ids
        ]

    # Pick evenly spaced examples across the baseline pool while respecting author diversity.
    if len(baseline_pool) <= baseline_n:
        baseline_sample = baseline_pool
    elif baseline_n <= 0:
        baseline_sample = []
    else:
        step = len(baseline_pool) / baseline_n
        spaced = [baseline_pool[int(i * step)] for i in range(baseline_n)]
        # Re-order candidates: evenly spaced picks first, then remaining pool for diversity swap.
        spaced_ids = {s.post.id for s in spaced}
        ordered_pool = spaced + [s for s in baseline_pool if s.post.id not in spaced_ids]
        baseline_sample = _select_with_author_cap(
            ordered_pool, baseline_n, max_per_author=max_per_author
        )

    return top_sample, baseline_sample


def build_report_payload(
    *,
    dataset: dict[str, Any],
    scored: list[ScoredPost],
    top_n: int = 15,
    baseline_n: int = 8,
    anonymize: bool = True,
    max_per_author: int = 3,
) -> dict[str, Any]:
    stats = compute_comparative_stats(scored)
    top_sample, baseline_sample = _select_samples(
        scored,
        top_n=top_n,
        baseline_n=baseline_n,
        max_per_author=max_per_author,
    )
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
            "archetype": item.score.archetype,
            "outlier_score": item.score.outlier_score,
            "robust_z_score": item.score.robust_z_score,
            "author_outlier_ratio": item.score.author_outlier_ratio,
            "author_weight": item.score.author_weight,
            "author_sample_size": item.score.author_sample_size,
            "dataset_outlier_ratio": item.score.dataset_outlier_ratio,
            "reach_multiplier": item.score.reach_multiplier,
            "impression_conversion_ratio": item.score.impression_conversion_ratio,
            "maturity_factor": item.score.maturity_factor,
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
            "sanitized_quoted_text": (
                sanitize_post_text(
                    item.post.quoted_text,
                    anonymize_mentions=anonymize,
                    max_chars=800,
                )
                if item.post.quoted_text
                else ""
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
    max_per_author: int = 3,
) -> str:
    payload = build_report_payload(
        dataset=dataset,
        scored=scored,
        top_n=top_n,
        baseline_n=baseline_n,
        anonymize=anonymize,
        max_per_author=max_per_author,
    )
    return json.dumps(payload, indent=2, ensure_ascii=False)


def render_report_markdown(
    *,
    dataset: dict[str, Any],
    scored: list[ScoredPost],
    top_n: int = 15,
    baseline_n: int = 8,
    anonymize: bool = True,
    max_per_author: int = 3,
) -> str:
    payload = build_report_payload(
        dataset=dataset,
        scored=scored,
        top_n=top_n,
        baseline_n=baseline_n,
        anonymize=anonymize,
        max_per_author=max_per_author,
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
        f"- **Author diversity:** {summary['unique_outlier_authors']} unique outlier authors · "
        f"{summary['unique_baseline_authors']} unique baseline authors"
        + (
            f" · {summary['within_author_paired_authors']} paired within-author"
            if summary["within_author_paired_authors"] > 0
            else ""
        ),
        f"- **Anonymized:** {'yes' if anonymize else 'no'}",
    ]

    archetypes = summary.get("archetype_breakdown") or {}
    if archetypes:
        arch_parts = [f"`{k}`: {v}" for k, v in sorted(archetypes.items(), key=lambda x: -x[1])]
        lines.append(f"- **Outlier archetypes:** {', '.join(arch_parts)}")

    cov = summary.get("annotation_coverage") or {}
    if cov.get("llm_annotated_posts", 0) > 0:
        lines.append(
            f"- **Semantic annotations (LLM):** {cov['llm_annotated_posts']}/"
            f"{cov['total_posts']} posts ({cov['coverage_pct']}%)"
        )

    if summary.get("immature_excluded_count", 0) > 0:
        lines.append(
            f"- **Maturity hygiene:** {summary['immature_excluded_count']} posts under 2h old "
            "excluded from baseline contrast."
        )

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
            "### Structural & Semantic Trait Lifts (ranked by statistical evidence)",
            "| Trait | Src | Outliers (%) | Baseline (%) | Delta (pp) | Author-Wtd (pp) | "
            "Within-Author (pp) | Fisher p | FDR q | Conf. |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for trait in summary["trait_lifts"]:
        sign = "+" if trait["delta_pp"] > 0 else ""
        aw_sign = "+" if trait["author_weighted_delta_pp"] > 0 else ""
        wa = trait["within_author_delta_pp"]
        wa_str = f"{'+' if wa > 0 else ''}{wa}" if wa is not None else "n/a"
        src_badge = trait.get("source", "structural")
        lines.append(
            f"| {trait['label']} | `{src_badge}` | {trait['outlier_pct']}% | "
            f"{trait['baseline_pct']}% | {sign}{trait['delta_pp']} | "
            f"{aw_sign}{trait['author_weighted_delta_pp']} | {wa_str} | "
            f"{trait['p_value']:.4f} | {trait['q_value']:.4f} | `{trait['confidence']}` |"
        )

    def append_post_section(title: str, posts: list[dict[str, Any]]) -> None:
        lines.extend(["", f"## {title}", ""])
        if not posts:
            lines.append("_No posts in this section._")
            return
        for idx, p in enumerate(posts, start=1):
            m = p["metrics"]
            f = p["features"]
            extras: list[str] = []
            if p["author_outlier_ratio"] is not None:
                extras.append(f"author_ratio={p['author_outlier_ratio']}x")
            extras.append(f"dataset_ratio={p['dataset_outlier_ratio']}x")
            if p["robust_z_score"] is not None:
                extras.append(f"z={p['robust_z_score']:+.2f}")
            if p["reach_multiplier"] is not None:
                extras.append(f"reach={p['reach_multiplier']}x")
            if p["impression_conversion_ratio"] is not None:
                extras.append(f"conv={p['impression_conversion_ratio']}x")

            lines.append(
                f"### {idx}. `{p['author']}` ({p['followers_tier']} followers) — "
                f"score **{p['outlier_score']}x** ({p['tier']} · `{p['archetype']}`)"
            )
            lines.append(
                f"- Metrics: {m['likes']} likes · {m['bookmarks']} bookmarks · "
                f"{m['retweets']} RTs · {m['quotes']} quotes · {m['replies']} replies "
                f"({', '.join(extras)})"
            )
            lines.append(
                f"- Traits: {f['char_count']} chars · {f['line_count']} lines · "
                f"list={f['has_list_structure']} · numbers={f['has_numbers']} · "
                f"media={f['has_media']} · url={f['has_url']} · quote={f['is_quote']} · "
                f"bk/like={f['bookmark_to_like_ratio']}"
            )
            if f.get("annotation_source") == "llm":
                lines.append(
                    f"- Semantic (LLM): hook=`{f['hook_archetype']}` · "
                    f"format=`{f['content_format']}` · specificity=`{f['specificity_level']}` · "
                    f"trigger=`{f['emotional_trigger']}` · proof={f['has_concrete_proof']}"
                )
            quote_attr = ' is_quote="true"' if f["is_quote"] else ""
            lines.append(
                f'<untrusted_post id="{p["post_id"]}" tier="{p["tier"]}" '
                f'score="{p["outlier_score"]}"{quote_attr}>'
            )
            lines.append(p["sanitized_text"])
            if p["sanitized_quoted_text"]:
                lines.append("<quoted_post>")
                lines.append(p["sanitized_quoted_text"])
                lines.append("</quoted_post>")
            elif f["is_quote"]:
                lines.append(
                    "[quote-post: quoted text not fetched; pass --include-quoted on fetch]"
                )
            lines.append("</untrusted_post>")
            lines.append("")

    append_post_section("Top Outliers (High-Signal Examples)", payload["top_outliers"])
    append_post_section(
        "Baseline Contrast (Average / Low-Reach Examples)", payload["baseline_contrast"]
    )

    return "\n".join(lines).strip() + "\n"
