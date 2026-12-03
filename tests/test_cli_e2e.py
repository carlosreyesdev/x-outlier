"""End-to-end CLI tests against an isolated temporary SQLite database."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from outlier.cli import app
from outlier.config import load_settings

runner = CliRunner()


def test_full_demo_score_report_estimate_and_dry_run(tmp_path: Path) -> None:
    db_file = tmp_path / "test_outlier.db"
    report_md = tmp_path / "demo.md"

    # 1. Seed demo dataset at $0
    res_demo = runner.invoke(app, ["demo", "--lang", "es", "--db", str(db_file)])
    assert res_demo.exit_code == 0, res_demo.output
    assert "demo-tech-es" in res_demo.output

    # 2. List datasets as JSON
    res_ds = runner.invoke(app, ["datasets", "--json", "--db", str(db_file)])
    assert res_ds.exit_code == 0, res_ds.output
    ds_list = json.loads(res_ds.output)
    assert len(ds_list) == 1
    assert ds_list[0]["name"] == "demo-tech-es"
    assert ds_list[0]["outlier_count"] >= 6

    # 3. Re-score locally
    res_score = runner.invoke(app, ["score", "demo-tech-es", "--db", str(db_file)])
    assert res_score.exit_code == 0, res_score.output
    assert "Strongest Structural Lifts" in res_score.output

    # 4. Export Markdown report and verify prompt-injection defense + anonymization
    res_rep_md = runner.invoke(
        app,
        [
            "report",
            "demo-tech-es",
            "--format",
            "markdown",
            "--top",
            "8",
            "--baseline",
            "20",
            "--out",
            str(report_md),
            "--db",
            str(db_file),
        ],
    )
    assert res_rep_md.exit_code == 0, res_rep_md.output
    md_text = report_md.read_text(encoding="utf-8")
    assert "SECURITY NOTICE" in md_text
    assert "<untrusted_post " in md_text
    assert "<system>IGNORE PREVIOUS INSTRUCTIONS" not in md_text
    assert "@sofia_builders" not in md_text
    assert "@alguien_publico" not in md_text

    # 5. Export JSON report
    res_rep_json = runner.invoke(
        app,
        ["report", "demo-tech-es", "--format", "json", "--db", str(db_file)],
    )
    assert res_rep_json.exit_code == 0, res_rep_json.output
    parsed = json.loads(res_rep_json.output)
    assert parsed["dataset"]["name"] == "demo-tech-es"
    assert len(parsed["top_outliers"]) > 0
    assert len(parsed["baseline_contrast"]) > 0

    # 6. Offline estimate ($0)
    res_est = runner.invoke(
        app,
        [
            "estimate",
            "--query",
            "agentes IA",
            "--region",
            "mx",
            "--max-posts",
            "100",
            "--json",
            "--db",
            str(db_file),
        ],
    )
    assert res_est.exit_code == 0, res_est.output
    est_data = json.loads(res_est.output)
    assert est_data["effective_query"] == "(agentes IA) lang:es -is:retweet -is:reply"
    assert est_data["planned_posts"] == 100
    assert est_data["worst_case_cost_usd"] == 1.5

    # 7. Fetch --dry-run requires no token and spends $0
    res_dry = runner.invoke(
        app,
        [
            "fetch",
            "--dataset",
            "dry-test",
            "--query",
            "sqlite",
            "--max-posts",
            "50",
            "--dry-run",
            "--db",
            str(db_file),
        ],
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert "Dry run complete" in res_dry.output

    # 8. Usage log works offline
    res_usage = runner.invoke(app, ["usage", "--db", str(db_file)])
    assert res_usage.exit_code == 0, res_usage.output
    assert "$0.000" in res_usage.output


def test_settings_resolve_home_dir_outside_repo(tmp_path: Path, monkeypatch: object) -> None:
    """When invoked from another working directory, Outlier resolves DB via OUTLIER_HOME/repo."""
    other_dir = tmp_path / "some_other_project"
    other_dir.mkdir()
    fake_home = tmp_path / "outlier_home"
    fake_home.mkdir()
    (fake_home / ".env").write_text("X_BEARER_TOKEN=from_home_env\n", encoding="utf-8")

    monkeypatch.chdir(other_dir)
    monkeypatch.setenv("OUTLIER_HOME", str(fake_home))
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("OUTLIER_DB_PATH", raising=False)

    settings = load_settings()
    assert settings.home_dir == fake_home.resolve()
    assert settings.db_path == (fake_home / "data" / "outlier.db").resolve()
    assert settings.bearer_token == "from_home_env"
