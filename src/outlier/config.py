"""Configuration and pricing settings loaded from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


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
    db_path: Path
    bearer_token: str | None
    default_max_cost_usd: float
    default_max_posts: int
    pricing: PricingConfig


def resolve_home_dir() -> Path:
    """Resolve Outlier's home directory for .env, default SQLite DB, and regions.toml.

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


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def load_settings(
    *,
    db_path_override: Path | None = None,
    env_file: Path | None = None,
) -> Settings:
    """Load settings from .env (cwd first, then Outlier home dir) and environment variables."""
    home_dir = resolve_home_dir()

    if env_file is not None:
        load_dotenv(env_file, override=False)
    else:
        cwd_env = Path.cwd() / ".env"
        if cwd_env.exists():
            load_dotenv(cwd_env, override=False)
        home_env = home_dir / ".env"
        if home_env.exists() and home_env.resolve() != cwd_env.resolve():
            load_dotenv(home_env, override=False)

    db_raw = os.getenv("OUTLIER_DB_PATH", "data/outlier.db")
    if db_path_override is not None:
        db_path = db_path_override
    else:
        candidate = Path(db_raw).expanduser()
        if candidate.is_absolute():
            db_path = candidate
        elif (Path.cwd() / candidate).exists():
            db_path = (Path.cwd() / candidate).resolve()
        else:
            db_path = (home_dir / candidate).resolve()

    token = os.getenv("X_BEARER_TOKEN")
    if token is not None:
        token = token.strip() or None

    pricing = PricingConfig(
        post_read=_env_float("X_COST_PER_POST_READ", 0.005),
        user_read=_env_float("X_COST_PER_USER_READ", 0.010),
        count_request=_env_float("X_COST_PER_COUNT_REQUEST", 0.005),
    )

    return Settings(
        home_dir=home_dir,
        db_path=db_path,
        bearer_token=token,
        default_max_cost_usd=_env_float("OUTLIER_DEFAULT_MAX_COST_USD", 1.00),
        default_max_posts=_env_int("OUTLIER_DEFAULT_MAX_POSTS", 100),
        pricing=pricing,
    )
