import os
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from vyasa.errors import ConfigError

DEFAULT_CONFIG_PATH = "/config/config.yaml"

DEFAULT_IGNORE = [
    "node_modules",
    "vendor",
    "dist",
    "build",
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    "target",
    "coverage",
    ".next",
    ".nuxt",
    ".cache",
    ".idea",
    ".vscode",
    ".gradle",
    "bin",
    "obj",
    ".terraform",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    "*.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "Cargo.lock",
    "composer.lock",
    "go.sum",
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.ico",
    "*.svg",
    "*.pdf",
    "*.zip",
    "*.tar.gz",
    "*.jar",
    "*.so",
    "*.dll",
    "*.exe",
    "*.woff",
    "*.woff2",
    "*.ttf",
    "*.mp4",
    "*.mp3",
]

_INTERVAL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.IGNORECASE)
_INTERVAL_UNITS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


def _read_secret(env_name: str, what: str) -> str:
    value = os.environ.get(env_name, "")
    if not value:
        raise ConfigError(f"{what} requires environment variable {env_name} to be set")
    return value


class GitLabSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = "https://gitlab.com"
    token_env: str = "GITLAB_TOKEN"
    groups: list[str] = []
    repos: list[str] = []
    exclude_repos: list[str] = []
    skip_archived: bool = True
    skip_forks: bool = True
    skip_empty: bool = True
    request_timeout: float = 30.0
    clone_depth: int = 1
    max_blob_size: str = "1m"

    def token(self) -> str:
        return _read_secret(self.token_env, "GitLab")


class IgnoreSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORE))
    extra_patterns: list[str] = []

    def all_patterns(self) -> list[str]:
        return list(dict.fromkeys([*self.patterns, *self.extra_patterns]))


class DigestSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_token_budget: int = 60000
    max_file_bytes: int = 200_000
    max_lines_per_file: int = 400
    outline_mode: Literal["treesitter", "none"] = "treesitter"
    tree_max_depth: int = 6
    tree_max_entries_per_dir: int = 30
    include_tests: bool = False


class BatchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_requests: int = Field(default=5, ge=1)
    poll_interval: timedelta = timedelta(minutes=5)
    max_wait: timedelta = timedelta(hours=26)
    fallback: Literal["sync", "next_cycle"] = "sync"
    max_batch_bytes: int = Field(default=150 * 1024 * 1024, gt=0, le=200 * 1024 * 1024)
    provider_only: list[str] = []

    @field_validator("poll_interval", "max_wait", mode="before")
    @classmethod
    def _parse_durations(cls, value: Any) -> Any:
        return parse_duration(value)


class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "LLM_API_KEY"
    model: str = "anthropic/claude-sonnet-4.5"
    reasoning_effort: Literal[
        "default", "none", "minimal", "low", "medium", "high", "xhigh", "max"
    ] = "low"
    reasoning_max_tokens: int | None = Field(default=None, gt=0)
    reasoning_exclude: bool = True
    reasoning_style: Literal["openrouter", "openai"] = "openrouter"
    max_output_tokens: int = 8000
    temperature: float | None = 0.2
    request_timeout: float = 600.0
    max_retries: int = 4
    extra_headers: dict[str, str] = {}
    extra_body: dict[str, Any] = {}
    mode: Literal["sync", "batch"] = "sync"
    batch: BatchSettings = Field(default_factory=BatchSettings)

    def api_key(self) -> str:
        return _read_secret(self.api_key_env, "LLM")

    @model_validator(mode="after")
    def _check_reasoning(self) -> "LLMSettings":
        if self.reasoning_max_tokens is None:
            return self
        if self.reasoning_style != "openrouter":
            raise ValueError("llm.reasoning_max_tokens requires llm.reasoning_style: openrouter")
        if self.reasoning_max_tokens >= self.max_output_tokens:
            raise ValueError(
                "llm.reasoning_max_tokens must be lower than llm.max_output_tokens "
                f"({self.reasoning_max_tokens} >= {self.max_output_tokens})"
            )
        return self

    @model_validator(mode="after")
    def _check_batch_mode(self) -> "LLMSettings":
        if self.mode == "batch" and self.reasoning_style != "openrouter":
            raise ValueError("llm.mode: batch requires llm.reasoning_style: openrouter")
        return self


class SkillSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str | None = None


class OpenVikingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = "http://openviking:1933"
    api_key_env: str = "OPENVIKING_API_KEY"
    prefix: str = "viking://resources/repos"
    processing_mode: Literal["semantic", "vector"] = "semantic"
    account: str | None = None
    user: str | None = None
    request_timeout: float = 120.0
    task_poll_interval: float = 3.0
    task_timeout: float = 1800.0
    delete_removed: bool = False

    def api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env) or None

    @property
    def ov_processing_mode(self) -> str:
        return {"semantic": "semantic_and_vectors", "vector": "vectors_only"}[self.processing_mode]


class IncrementalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_changed_files_ratio: float = 0.3
    max_diff_tokens: int = 30000
    full_refresh_every: int = 10
    full_refresh_max_age_days: int = 30
    feed_previous_on_full: bool = False


def parse_duration(value: Any) -> Any:
    """Accept '90s', '30m', '6h', '1d', or a number of seconds; other values pass through."""
    if isinstance(value, bool):
        raise ValueError("duration must be a number of seconds or a string like '6h'")
    if isinstance(value, int | float):
        return timedelta(seconds=value)
    if isinstance(value, str):
        match = _INTERVAL_RE.match(value)
        if match:
            amount, unit = match.groups()
            return timedelta(seconds=float(amount) * _INTERVAL_UNITS[unit.lower()])
    return value


class ScheduleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interval: timedelta = timedelta(hours=6)
    concurrency: int = 4
    run_on_start: bool = True

    @field_validator("interval", mode="before")
    @classmethod
    def _parse_interval(cls, value: Any) -> Any:
        return parse_duration(value)


class StateSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: str = "/data"

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "vyasa.db"

    @property
    def work_dir(self) -> Path:
        return Path(self.data_dir) / "work"


class LoggingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    level: str = "INFO"
    json_logs: bool = Field(default=True, alias="json")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VYASA_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    gitlab: GitLabSettings = Field(default_factory=GitLabSettings)
    ignore: IgnoreSettings = Field(default_factory=IgnoreSettings)
    digest: DigestSettings = Field(default_factory=DigestSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    skill: SkillSettings = Field(default_factory=SkillSettings)
    openviking: OpenVikingSettings = Field(default_factory=OpenVikingSettings)
    incremental: IncrementalSettings = Field(default_factory=IncrementalSettings)
    schedule: ScheduleSettings = Field(default_factory=ScheduleSettings)
    state: StateSettings = Field(default_factory=StateSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, YamlConfigSettingsSource(settings_cls))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        """Load settings from YAML, overridden by VYASA_* env vars.

        Path precedence: explicit argument, then VYASA_CONFIG, then DEFAULT_CONFIG_PATH.
        A missing file is an error only when it was given explicitly.
        """
        explicit = path is not None or bool(os.environ.get("VYASA_CONFIG"))
        yaml_path = Path(
            path if path is not None else os.environ.get("VYASA_CONFIG") or DEFAULT_CONFIG_PATH
        )
        if not yaml_path.is_file():
            if explicit:
                raise ConfigError(f"config file not found: {yaml_path}")
            yaml_path = None

        class _Bound(cls):
            model_config = SettingsConfigDict(yaml_file=str(yaml_path) if yaml_path else None)

        try:
            return _Bound()
        except ValidationError as exc:
            raise ConfigError(f"invalid configuration in {yaml_path}: {exc}") from exc
