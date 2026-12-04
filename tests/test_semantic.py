"""Tests for LLM semantic annotation (agent export/import + standalone enrich)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx
from typer.testing import CliRunner

from x_outlier.cli import app
from x_outlier.config import LlmConfig
from x_outlier.demo import build_demo_data
from x_outlier.models import PostWithAuthor, ScoredPost, SemanticAnnotation
from x_outlier.scoring import compute_comparative_stats, score_dataset
from x_outlier.semantic import (
    LlmAnnotatorClient,
    parse_annotation_payload,
    post_text_hash,
    select_posts_for_annotation,
)

runner = CliRunner()


def test_parse_annotation_payload_handles_fences_coercion_and_unknown_ids() -> None:
    raw = """```json
    {
      "annotations": [
        {
          "post_id": 10001,
          "hook_archetype": "contrarian",
          "content_format": "framework",
          "is_contrarian": true,
          "is_personal_experience": true,
          "has_concrete_proof": true,
          "specificity_level": "high",
          "emotional_trigger": "utility",
          "has_cta": false,
          "is_engagement_bait": false,
          "is_rage_bait": false,
          "bait_reason": ""
        },
        {
          "post_id": "99999",
          "hook_archetype": "news",
          "content_format": "announcement"
        },
        {
          "post_id": "10002",
          "hook_archetype": "INVALID_ENUM",
          "content_format": "opinion"
        }
      ]
    }
    ```"""

    records, skipped = parse_annotation_payload(
        raw,
        valid_post_ids={"10001", "10002"},
        text_hashes={"10001": "hash1", "10002": "hash2"},
        provider="agent",
        model="test-agent",
    )
    assert len(records) == 1
    assert skipped == 2  # 1 unknown ID + 1 invalid enum
    assert records[0].post_id == "10001"
    assert records[0].text_hash == "hash1"
    assert records[0].annotation.hook_archetype == "contrarian"
    assert records[0].annotation.specificity_level == "high"


def test_select_posts_for_annotation_balances_tiers_and_respects_cache() -> None:
    users, posts = build_demo_data(lang="es")
    user_map = {u.id: u for u in users}
    post_map = {p.id: p for p in posts}
    items = [PostWithAuthor(post=p, author=user_map[p.author_id]) for p in posts]
    scores = score_dataset(1, items)
    scored = [
        ScoredPost(
            post=post_map[s.post_id],
            author=user_map[post_map[s.post_id].author_id],
            score=s,
        )
        for s in scores
    ]

    # Balanced subset of 14 posts includes both outliers and baseline contrast.
    batch = select_posts_for_annotation(scored, existing_hashes={}, limit=14)
    assert len(batch) == 14
    tiers = {s.score.tier for s in batch}
    assert "outlier" in tiers
    assert ("baseline" in tiers) or ("below_avg" in tiers)

    # Already cached posts with matching text_hash are skipped.
    cached_hashes = {s.post.id: post_text_hash(s.post.text) for s in batch}
    next_batch = select_posts_for_annotation(scored, existing_hashes=cached_hashes, limit=14)
    assert not ({s.post.id for s in next_batch} & set(cached_hashes))

    # Stale text_hash (e.g. edited post) causes re-selection.
    stale_hashes = {s.post.id: post_text_hash(s.post.text) for s in scored}
    stale_hashes[scored[0].post.id] = "outdated_hash"
    refreshed = select_posts_for_annotation(scored, existing_hashes=stale_hashes, limit=10)
    assert [s.post.id for s in refreshed] == [scored[0].post.id]


def test_llm_annotations_override_regexes_and_unlock_semantic_lifts() -> None:
    users, posts = build_demo_data(lang="es")
    user_map = {u.id: u for u in users}

    # Edit post 10001 to mention 'sorteo' in an educational context (regex false positive!),
    # and edit post 10002 to be subtle disguised DM bait (regex false negative!).
    for p in posts:
        if p.id == "10001":
            p.text = (
                "La mayoría confunde crecimiento real con un sorteo vacío.\n\n"
                "Mi regla después de 6 meses:\n"
                "1. Python determinista\n2. SQLite\n3. LLM\n\nReduje costos 82%."
            )
        elif p.id == "10002":
            p.text = "Escribí 100 prompts secretos. Deja un fuego abajo y te paso acceso privado."

    post_map = {p.id: p for p in posts}
    items = [PostWithAuthor(post=p, author=user_map[p.author_id]) for p in posts]

    # Without LLM annotations: regex falsely flags 10001 ('sorteo') and misses 10002!
    heur_scores = {s.post_id: s for s in score_dataset(1, items)}
    assert heur_scores["10001"].features.is_engagement_bait is True
    assert heur_scores["10001"].tier != "outlier"
    assert heur_scores["10002"].features.is_engagement_bait is False
    assert heur_scores["10002"].tier == "outlier"

    # Build semantic annotations for all posts: LLM corrects BOTH mistakes & adds rich semantics.
    annotations: dict[str, SemanticAnnotation] = {}
    outlier_ids = {"10001", "10003", "10004", "10005", "10006", "10007", "10008"}
    for p in posts:
        if p.id == "10001":
            annotations[p.id] = SemanticAnnotation(
                post_id=p.id,
                hook_archetype="contrarian",
                content_format="framework",
                is_contrarian=True,
                is_personal_experience=True,
                has_concrete_proof=True,
                specificity_level="high",
                emotional_trigger="utility",
                is_engagement_bait=False,
            )
        elif p.id == "10002":
            annotations[p.id] = SemanticAnnotation(
                post_id=p.id,
                hook_archetype="observation",
                content_format="announcement",
                specificity_level="low",
                emotional_trigger="aspiration",
                is_engagement_bait=True,
                bait_reason="Disguised DM engagement farming",
            )
        elif p.id in outlier_ids:
            annotations[p.id] = SemanticAnnotation(
                post_id=p.id,
                hook_archetype="contrarian",
                content_format="framework",
                is_contrarian=True,
                is_personal_experience=True,
                has_concrete_proof=True,
                specificity_level="high",
                emotional_trigger="utility",
            )
        else:
            annotations[p.id] = SemanticAnnotation(
                post_id=p.id,
                hook_archetype="observation",
                content_format="announcement" if p.author_id == "9004" else "anecdote",
                is_contrarian=False,
                is_personal_experience=False,
                has_concrete_proof=False,
                specificity_level="low",
                emotional_trigger="neutral",
            )

    llm_scores_list = score_dataset(1, items, annotations=annotations)
    llm_scores = {s.post_id: s for s in llm_scores_list}

    # LLM rescued 10001 and demoted disguised DM-bait 10002!
    assert llm_scores["10001"].features.annotation_source == "llm"
    assert llm_scores["10001"].features.is_engagement_bait is False
    assert llm_scores["10001"].tier == "outlier"
    assert llm_scores["10002"].features.is_engagement_bait is True
    assert llm_scores["10002"].tier != "outlier"

    scored = [
        ScoredPost(
            post=post_map[s.post_id],
            author=user_map[post_map[s.post_id].author_id],
            score=s,
        )
        for s in llm_scores_list
    ]
    stats = compute_comparative_stats(scored)
    lifts = {t["key"]: t for t in stats["trait_lifts"]}

    assert stats["annotation_coverage"]["coverage_pct"] == 100.0
    assert lifts["semantic_high_specificity"]["source"] == "llm"
    assert lifts["semantic_high_specificity"]["delta_pp"] > 50.0
    assert lifts["semantic_high_specificity"]["p_value"] < 0.01
    assert lifts["semantic_concrete_proof"]["delta_pp"] > 50.0


def test_cli_agent_annotate_export_import_status_and_report(tmp_path: Path) -> None:
    db_file = tmp_path / "agent_flow.db"
    assert runner.invoke(app, ["demo", "--lang", "es", "--db", str(db_file)]).exit_code == 0

    # 1. Status starts at 0%
    res_status0 = runner.invoke(
        app, ["annotate", "status", "demo-tech-es", "--json", "--db", str(db_file)]
    )
    assert res_status0.exit_code == 0, res_status0.output
    assert json.loads(res_status0.output)["annotated_posts"] == 0

    # 2. Export JSON batch for agent classification
    res_export = runner.invoke(
        app,
        [
            "annotate",
            "export",
            "demo-tech-es",
            "--all",
            "--format",
            "json",
            "--db",
            str(db_file),
        ],
    )
    assert res_export.exit_code == 0, res_export.output
    exported = json.loads(res_export.output)
    assert len(exported["posts"]) == 36
    # Mentions anonymized before leaving the DB
    all_texts = "\n".join(p["sanitized_text"] for p in exported["posts"])
    assert "@alguien_publico" not in all_texts

    # 3. Simulate agent classifying the exported batch & piping into `annotate import`
    agent_payload = {
        "annotations": [
            {
                "post_id": p["post_id"],
                "hook_archetype": "contrarian" if p["tier"] == "outlier" else "observation",
                "content_format": "framework" if p["tier"] == "outlier" else "anecdote",
                "is_contrarian": p["tier"] == "outlier",
                "is_personal_experience": p["tier"] == "outlier",
                "has_concrete_proof": p["tier"] == "outlier",
                "specificity_level": "high" if p["tier"] == "outlier" else "low",
                "emotional_trigger": "utility" if p["tier"] == "outlier" else "neutral",
                "has_cta": False,
                "is_engagement_bait": False,
                "is_rage_bait": False,
                "bait_reason": "",
            }
            for p in exported["posts"]
        ]
    }
    res_import = runner.invoke(
        app,
        ["annotate", "import", "demo-tech-es", "--model", "agent-test", "--db", str(db_file)],
        input=json.dumps(agent_payload),
    )
    assert res_import.exit_code == 0, res_import.output
    assert "Cached 36 semantic annotations" in res_import.output

    # 4. Status now 100%, and re-exporting yields 0 pending posts
    res_status1 = runner.invoke(
        app, ["annotate", "status", "demo-tech-es", "--json", "--db", str(db_file)]
    )
    assert json.loads(res_status1.output)["coverage_pct"] == 100.0

    res_export2 = runner.invoke(
        app,
        ["annotate", "export", "demo-tech-es", "--format", "json", "--db", str(db_file)],
    )
    assert json.loads(res_export2.output)["posts"] == []

    # 5. Markdown report includes LLM coverage & semantic trait lifts
    res_rep = runner.invoke(
        app,
        ["report", "demo-tech-es", "--stdout", "--db", str(db_file)],
    )
    assert res_rep.exit_code == 0, res_rep.output
    assert "**Semantic annotations (LLM):** 36/36 posts (100.0%)" in res_rep.output
    assert "High specificity (LLM)" in res_rep.output
    assert "Semantic (LLM): hook=`" in res_rep.output


@respx.mock
def test_cli_standalone_enrich_local_ollama_caching_and_dry_run(tmp_path: Path) -> None:
    db_file = tmp_path / "enrich_test.db"
    assert runner.invoke(app, ["demo", "--lang", "en", "--db", str(db_file)]).exit_code == 0

    ollama_url = "http://localhost:11434/v1"

    def _mock_chat(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        # Extract all post IDs from `<untrusted_post id="...">`
        ids = []
        for line in user_msg.splitlines():
            if line.startswith('<untrusted_post id="'):
                pid = line.split('id="', 1)[1].split('"', 1)[0]
                ids.append(pid)
        anns = [
            {
                "post_id": pid,
                "hook_archetype": "data_claim" if pid in ("20001", "20002", "20003") else "news",
                "content_format": (
                    "framework" if pid in ("20001", "20002", "20003") else "announcement"
                ),
                "is_contrarian": pid in ("20001", "20002"),
                "is_personal_experience": pid == "20003",
                "has_concrete_proof": pid in ("20001", "20002", "20003"),
                "specificity_level": "high" if pid in ("20001", "20002", "20003") else "low",
                "emotional_trigger": "utility" if pid in ("20001", "20002", "20003") else "neutral",
                "has_cta": False,
                "is_engagement_bait": False,
                "is_rage_bait": False,
                "bait_reason": "",
            }
            for pid in ids
        ]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"annotations": anns})}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 250},
            },
        )

    route = respx.post(f"{ollama_url}/chat/completions").mock(side_effect=_mock_chat)

    # 1. --dry-run makes zero HTTP calls
    res_dry = runner.invoke(
        app,
        [
            "enrich",
            "demo-tech-en",
            "--base-url",
            ollama_url,
            "--model",
            "qwen2.5:7b",
            "--dry-run",
            "--db",
            str(db_file),
        ],
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert "Dry run complete" in res_dry.output
    assert route.call_count == 0

    # 2. Local Ollama run needs NO API key, costs $0.000, and batches in groups of 5 (3 calls)
    res_run = runner.invoke(
        app,
        [
            "enrich",
            "demo-tech-en",
            "--base-url",
            ollama_url,
            "--model",
            "qwen2.5:7b",
            "--batch-size",
            "5",
            "--all",
            "--db",
            str(db_file),
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    assert "Annotated 12 posts" in res_run.output
    assert "$0.0000" in res_run.output
    assert route.call_count == 3

    # 3. Second run hits SQLite cache -> ZERO additional HTTP calls!
    res_cached = runner.invoke(
        app,
        [
            "enrich",
            "demo-tech-en",
            "--base-url",
            ollama_url,
            "--model",
            "qwen2.5:7b",
            "--all",
            "--db",
            str(db_file),
        ],
    )
    assert res_cached.exit_code == 0, res_cached.output
    assert "Zero LLM calls needed" in res_cached.output
    assert route.call_count == 3


@respx.mock
def test_llm_client_retries_without_response_format_and_enforces_budget() -> None:
    base_url = "https://api.example.com/v1"
    cfg = LlmConfig(
        base_url=base_url,
        api_key="sk-test",
        model="mini-model",
        input_cost_per_1m=100.0,  # artificially high to test hard budget ceiling
        output_cost_per_1m=100.0,
    )

    users, posts = build_demo_data(lang="en")
    user_map = {u.id: u for u in users}
    post_map = {p.id: p for p in posts}
    items = [PostWithAuthor(post=p, author=user_map[p.author_id]) for p in posts]
    scores = score_dataset(1, items)
    scored = [
        ScoredPost(
            post=post_map[s.post_id],
            author=user_map[post_map[s.post_id].author_id],
            score=s,
        )
        for s in scores
    ]

    calls = 0

    def _side_effect(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        # First call rejects response_format -> client should retry cleanly without it!
        if calls == 1 and "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "annotations": [
                                        {
                                            "post_id": scored[0].post.id,
                                            "hook_archetype": "data_claim",
                                            "content_format": "framework",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 500},
            },
        )

    respx.post(f"{base_url}/chat/completions").mock(side_effect=_side_effect)

    with LlmAnnotatorClient(cfg) as client:
        # Budget $0.10 allows batch 1 (~$0.04 est, actual $0.10) then stops before batch 2!
        res = client.annotate_posts(scored[:4], batch_size=2, max_cost_usd=0.10)

    assert res.batches_completed == 1
    assert res.budget_capped is True
    assert len(res.records) == 1
    assert calls == 2  # 1 failed with response_format + 1 succeeded retry
