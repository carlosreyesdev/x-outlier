"""Configuration and pricing settings loaded from environment / .env."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values

SAFE_ARTIFACT_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REPORT_FORMAT_EXTENSIONS: dict[str, str] = {
    "markdown": "md",
    "json": "json",
}


def validate_artifact_slug(name: str) -> str:
    """Validate that a dataset/artifact slug is a safe single filename component."""
    cleaned = name.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or "\x00" in cleaned
        or not SAFE_ARTIFACT_SLUG_RE.match(cleaned)
    ):
        raise ValueError(
            f"Invalid artifact name '{name}'. Use alphanumeric characters, '.', '-', or '_' "
            "without path separators or '..'."
        )
    return cleaned


def validate_safe_dir(path: Path, *, create: bool = False) -> Path:
    """Ensure a target directory is not a symlink or non-directory file.

    When `create=True`, creates the directory if missing after validating it.
    """
    cwd = Path.cwd().resolve()
    try:
        rel_to_cwd = path.relative_to(cwd)
    except ValueError:
        rel_to_cwd = None

    if rel_to_cwd is not None:
        current = cwd
        for part in rel_to_cwd.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"{current} is a symlink.")
    elif path.is_symlink():
        raise ValueError(f"{path} is a symlink.")

    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{path} is not a directory.")
    elif create:
        if path.parent.is_symlink():
            raise ValueError(f"{path.parent} is a symlink.")
        path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def resolve_artifact_path(
    base_dir: Path,
    slug: str,
    ext: str,
    *,
    create_dir: bool = False,
) -> Path:
    """Safely resolve `<base_dir>/<slug>.<ext>` while blocking traversal and symlinks."""
    safe_base = validate_safe_dir(base_dir, create=create_dir)
    norm_ext = ext.lstrip(".").lower()
    if not norm_ext:
        raise ValueError("Artifact extension cannot be empty.")

    raw_slug = slug.strip()
    suffix = f".{norm_ext}"
    if raw_slug.lower().endswith(suffix):
        raw_slug = raw_slug[: -len(suffix)]

    safe_slug = validate_artifact_slug(raw_slug)
    candidate = safe_base / f"{safe_slug}{suffix}"
    if candidate.is_symlink():
        raise ValueError(f"{candidate} is a symlink.")
    if candidate.exists() and candidate.is_dir():
        raise ValueError(f"{candidate} is a directory.")
    if not candidate.resolve().is_relative_to(safe_base):
        raise ValueError(f"Resolved path {candidate} escapes {safe_base}.")
    return candidate


def list_safe_artifacts(base_dir: Path, extensions: tuple[str, ...]) -> list[Path]:
    """List non-symlink artifact files inside `base_dir` without creating missing directories."""
    safe_base = validate_safe_dir(base_dir, create=False)
    if not safe_base.exists():
        return []
    norm_exts = {f".{e.lstrip('.').lower()}" for e in extensions}
    artifacts: list[Path] = []
    for entry in safe_base.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        if entry.suffix.lower() not in norm_exts:
            continue
        if not entry.resolve().is_relative_to(safe_base):
            continue
        artifacts.append(entry)
    return sorted(artifacts, key=lambda p: p.name.lower())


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
class LlmConfig:
    """OpenAI-compatible LLM settings for standalone `x-outlier enrich`."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    model: str = "gpt-4o-mini"
    input_cost_per_1m: float = 0.15
    output_cost_per_1m: float = 0.60

    @property
    def is_local(self) -> bool:
        host = (urlparse(self.base_url).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")

    def estimate_cost(self, *, input_tokens: int, output_tokens: int) -> float:
        if self.is_local:
            return 0.0
        cost = (
            (input_tokens / 1_000_000.0) * self.input_cost_per_1m
            + (output_tokens / 1_000_000.0) * self.output_cost_per_1m
        )
        return round(cost, 6)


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
    llm: LlmConfig = LlmConfig()

    def report_path(
        self,
        dataset: str,
        fmt: str = "markdown",
        *,
        reports_dir: Path | None = None,
        create_dir: bool = False,
    ) -> Path:
        fmt_norm = fmt.strip().lower()
        ext = REPORT_FORMAT_EXTENSIONS.get(fmt_norm)
        if ext is None:
            raise ValueError("Format must be 'markdown' or 'json'.")
        target_dir = reports_dir if reports_dir is not None else self.reports_dir
        return resolve_artifact_path(target_dir, dataset, ext, create_dir=create_dir)

    def playbook_path(
        self,
        dataset: str,
        *,
        playbooks_dir: Path | None = None,
        create_dir: bool = False,
    ) -> Path:
        target_dir = playbooks_dir if playbooks_dir is not None else self.playbooks_dir
        return resolve_artifact_path(target_dir, dataset, "md", create_dir=create_dir)


def resolve_home_dir() -> Path:
    """Resolve x-outlier's read-only config/install root (.env, .env.example, regions.toml).

    Priority:
    1. `X_OUTLIER_HOME` environment variable (if set).
    2. Editable repository root containing `pyproject.toml`
       (works when installed via `uv tool install -e .`).
    3. Current working directory.
    """
    env_home = os.getenv("X_OUTLIER_HOME")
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


def _resolve_dir_override(workspace_dir: Path, override: Path | None, default_name: str) -> Path:
    if override is None:
        return workspace_dir / default_name
    expanded = override.expanduser()
    return expanded if expanded.is_absolute() else workspace_dir / expanded


def load_settings(
    *,
    db_path_override: Path | None = None,
    reports_dir_override: Path | None = None,
    playbooks_dir_override: Path | None = None,
    env_file: Path | None = None,
) -> Settings:
    """Load settings: read-only config from cwd/home_dir, mutable state strictly in cwd."""
    workspace_dir = Path.cwd().resolve()
    home_dir = resolve_home_dir()
    env = _load_env_map(workspace_dir=workspace_dir, home_dir=home_dir, env_file=env_file)

    data_dir = workspace_dir / "data"
    reports_dir = _resolve_dir_override(workspace_dir, reports_dir_override, "reports")
    playbooks_dir = _resolve_dir_override(workspace_dir, playbooks_dir_override, "playbooks")

    db_raw = env.get("X_OUTLIER_DB_PATH", "data/x-outlier.db")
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

    llm_config = LlmConfig(
        base_url=env.get("X_OUTLIER_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        api_key=env.get("X_OUTLIER_LLM_API_KEY") or env.get("OPENAI_API_KEY") or None,
        model=env.get("X_OUTLIER_LLM_MODEL", "gpt-4o-mini"),
        input_cost_per_1m=_cfg_float(env, "X_OUTLIER_LLM_INPUT_COST_PER_1M", 0.15),
        output_cost_per_1m=_cfg_float(env, "X_OUTLIER_LLM_OUTPUT_COST_PER_1M", 0.60),
    )

    return Settings(
        home_dir=home_dir,
        workspace_dir=workspace_dir,
        data_dir=data_dir,
        reports_dir=reports_dir,
        playbooks_dir=playbooks_dir,
        db_path=db_path,
        bearer_token=token,
        default_max_cost_usd=_cfg_float(env, "X_OUTLIER_DEFAULT_MAX_COST_USD", 1.00),
        default_max_posts=_cfg_int(env, "X_OUTLIER_DEFAULT_MAX_POSTS", 100),
        pricing=pricing,
        llm=llm_config,
    )
