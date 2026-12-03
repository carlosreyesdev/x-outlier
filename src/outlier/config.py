"""Configuration and pricing settings loaded from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class PricingConfig:
    """Official X API v2 pay-per-use unit rates in USD."""

    post_read: float = 0.005
    user_read: float = 0.010
    count_request: float = 0.005

    def estimate_fetch(
        self,
        *,
        posts: int = 0,
        users: int = 0,
        count_requests: int = 0,
    ) -> float:
        total = (
            posts * self.post_read + users * self.user_read + count_requests * self.count_request
        )
        return round(total, 6)


@dataclass(frozen=True)
class Settings:
    home_dir: Path
    workspace_dir: Path
    data_dir: Path
    reports_dir: Path
    playbooks_dir: Path
    db_path: Path
    bearer_token: str | None
    default_max_cost_usd: float
    default_max_posts: int
    pricing: PricingConfig


def resolve_home_dir() -> Path:
    """Resolve Outlier's read-only config/install root (.env fallback, .env.example, regions.toml).

    Priority:
    1. `OUTLIER_HOME` environment variable (if set).
    2. Editable repository root containing `pyproject.toml`
       (works when installed via `uv tool install -e .`).
    3. Current working directory.
    """
    env_home = os.getenv("OUTLIER_HOME")
    if env_home and env_home.strip():
        return Path(env_home).expanduser().resolve()

    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").exists():
        return repo_root

    return Path.cwd().resolve()


def _load_env_map(
    *,
    workspace_dir: Path,
    home_dir: Path,
    env_file: Path | None,
) -> dict[str, str]:
    """Merge read-only config values: process env > cwd/.env > home_dir/.env."""
    merged: dict[str, str] = {}

    if env_file is not None:
        sources = [env_file]
    else:
        cwd_env = workspace_dir / ".env"
        home_env = home_dir / ".env"
        sources = []
        if home_env.exists() and home_env.resolve() != cwd_env.resolve():
            sources.append(home_env)
        if cwd_env.exists():
            sources.append(cwd_env)

    for src in sources:
        for key, value in dotenv_values(src).items():
            if value is not None and value.strip():
                merged[key] = value.strip()

    for key, value in os.environ.items():
        if value.strip():
            merged[key] = value.strip()

    return merged


def _cfg_float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if not raw:
        return default
    return float(raw)


def _cfg_int(env: dict[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if not raw:
        return default
    return int(raw)


def load_settings(
    *,
    db_path_override: Path | None = None,
    env_file: Path | None = None,
) -> Settings:
    """Load settings: read-only config from cwd/home_dir, mutable state strictly in cwd."""
    workspace_dir = Path.cwd().resolve()
    home_dir = resolve_home_dir()
    env = _load_env_map(workspace_dir=workspace_dir, home_dir=home_dir, env_file=env_file)

    data_dir = workspace_dir / "data"
    reports_dir = workspace_dir / "reports"
    playbooks_dir = workspace_dir / "playbooks"

    db_raw = env.get("OUTLIER_DB_PATH", "data/outlier.db")
    if db_path_override is not None:
        db_path = db_path_override.expanduser()
    else:
        candidate = Path(db_raw).expanduser()
        if candidate.is_absolute():
            db_path = candidate
        else:
            db_path = (workspace_dir / candidate).resolve()

    token = env.get("X_BEARER_TOKEN") or None

    pricing = PricingConfig(
        post_read=_cfg_float(env, "X_COST_PER_POST_READ", 0.005),
        user_read=_cfg_float(env, "X_COST_PER_USER_READ", 0.010),
        count_request=_cfg_float(env, "X_COST_PER_COUNT_REQUEST", 0.005),
    )

    return Settings(
        home_dir=home_dir,
        workspace_dir=workspace_dir,
        data_dir=data_dir,
        reports_dir=reports_dir,
        playbooks_dir=playbooks_dir,
        db_path=db_path,
        bearer_token=token,
        default_max_cost_usd=_cfg_float(env, "OUTLIER_DEFAULT_MAX_COST_USD", 1.00),
        default_max_posts=_cfg_int(env, "OUTLIER_DEFAULT_MAX_POSTS", 100),
        pricing=pricing,
    )
