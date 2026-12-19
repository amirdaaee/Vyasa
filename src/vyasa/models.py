from dataclasses import dataclass, field
from typing import Literal


@dataclass(slots=True)
class Repo:
    project_id: int
    path_with_namespace: str
    name: str
    default_branch: str | None
    http_url_to_repo: str
    web_url: str
    description: str | None = None
    topics: list[str] = field(default_factory=list)
    archived: bool = False
    forked: bool = False
    empty_repo: bool = False
    last_activity_at: str | None = None

    @property
    def group_path(self) -> str:
        return self.path_with_namespace.rpartition("/")[0]

    @property
    def slug(self) -> str:
        return self.path_with_namespace.rsplit("/", 1)[-1]


@dataclass(slots=True)
class FileEntry:
    path: str
    size: int
    tier: str
    language: str | None = None


@dataclass(slots=True)
class Digest:
    text: str
    token_count: int
    mode: Literal["full", "outline", "mixed"]
    files_included: int
    files_outlined: int
    files_skipped: int
    truncated: bool


@dataclass(slots=True)
class ChangeSet:
    from_sha: str
    to_sha: str
    changed_files: list[str]
    added: list[str]
    deleted: list[str]
    renamed: list[tuple[str, str]]
    diff_text: str
    diff_tokens: int
    truncated: bool


@dataclass(slots=True)
class LLMResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int = 0
    cost_usd: float | None = None


@dataclass(slots=True)
class RepoState:
    project_id: int
    path_with_namespace: str
    last_sha: str | None
    skill_hash: str | None
    model_hash: str | None
    sections: dict[str, str]
    last_full_at: str | None
    incremental_count: int
    last_ingested_at: str | None
    last_status: str | None
    last_error: str | None
    ov_uri: str | None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    # Set by `vyasa refresh`; owned by StateStore.request_refresh/clear_refresh, not save().
    refresh_requested: bool = False
