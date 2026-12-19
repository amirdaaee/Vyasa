import asyncio
import re
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from vyasa.config import Settings
from vyasa.errors import GitLabError, LLMError, VyasaError
from vyasa.llm import LLMClient, Skill, build_full_messages, build_update_messages
from vyasa.llm.client import build_body
from vyasa.log import get_logger
from vyasa.memory import OpenVikingClient
from vyasa.models import ChangeSet, LLMResult, Repo, RepoState
from vyasa.processor import (
    SECTIONS,
    build_full_digest,
    build_incremental_digest,
    is_no_changes,
    merge_sections,
    parse_sections,
    render_section,
    walk_repo,
)
from vyasa.repos import GitLabClient, IgnoreMatcher, clone_repo, remove_tree
from vyasa.state import PendingJob, StateStore

UNKNOWN_SECTION = "Unknown — not evident from the digest."
OK_STATUSES = ("ok", "no_changes")
MAX_ERROR_CHARS = 1000
LOG_PREVIEW_CHARS = 500
TAG_VALUE_MAX = 200
_TAG_UNSAFE = re.compile(r"[^A-Za-z0-9._/-]+")

log = get_logger(__name__)


class Outcome(StrEnum):
    SKIPPED = "skipped"
    NO_CHANGES = "no_changes"
    FULL = "full"
    INCREMENTAL = "incremental"
    ERROR = "error"


@dataclass(slots=True)
class RepoResult:
    repo: Repo
    outcome: Outcome
    sha: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    duration_s: float = 0.0


@dataclass(slots=True)
class PreparedRequest:
    repo: Repo
    mode: Outcome
    sha: str
    from_sha: str | None
    system: str
    user: str
    languages: dict[str, float]
    skill_hash: str
    model_hash: str
    digest_tokens: int = 0
    digest_files: int = 0
    digest_truncated: bool = False


@dataclass(slots=True)
class _Progress:
    sha: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, result: LLMResult) -> None:
        self.prompt_tokens += result.prompt_tokens
        self.completion_tokens += result.completion_tokens
        self.cost_usd += result.cost_usd or 0.0


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _blank_state(repo: Repo) -> RepoState:
    return RepoState(
        project_id=repo.project_id,
        path_with_namespace=repo.path_with_namespace,
        last_sha=None,
        skill_hash=None,
        model_hash=None,
        sections={},
        last_full_at=None,
        incremental_count=0,
        last_ingested_at=None,
        last_status=None,
        last_error=None,
        ov_uri=None,
    )


def _with_usage(state: RepoState, progress: _Progress) -> RepoState:
    return replace(
        state,
        total_prompt_tokens=state.total_prompt_tokens + progress.prompt_tokens,
        total_completion_tokens=state.total_completion_tokens + progress.completion_tokens,
        total_cost_usd=state.total_cost_usd + progress.cost_usd,
    )


def _within(timestamp: str | None, max_age: timedelta) -> bool:
    if not timestamp:
        return False
    parsed = datetime.fromisoformat(timestamp)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return datetime.now(UTC) - parsed < max_age


def _tag_value(value: str) -> str:
    return _TAG_UNSAFE.sub("-", value)[:TAG_VALUE_MAX]


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        gitlab: GitLabClient,
        llm: LLMClient,
        ov: OpenVikingClient,
        store: StateStore,
        skill: Skill,
        ignore: IgnoreMatcher,
    ) -> None:
        self._settings = settings
        self._gitlab = gitlab
        self._llm = llm
        self._ov = ov
        self._store = store
        self._skill = skill
        self._ignore = ignore

    async def process_repo(self, repo: Repo) -> RepoResult:
        started = time.monotonic()
        prepared = await self.prepare(repo, started=started)
        if isinstance(prepared, RepoResult):
            return prepared
        return await self.run(prepared, started=started)

    async def prepare(
        self, repo: Repo, *, started: float | None = None
    ) -> PreparedRequest | RepoResult:
        started = time.monotonic() if started is None else started
        progress = _Progress()
        bound = log.bind(repo=repo.path_with_namespace, project_id=repo.project_id)
        try:
            prepared = await self._prepare(repo, progress, bound)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._failed(repo, exc, progress, bound, started)
        if isinstance(prepared, PreparedRequest):
            return prepared
        return self._done(repo, prepared, progress, started, bound)

    async def run(self, prepared: PreparedRequest, *, started: float | None = None) -> RepoResult:
        started = time.monotonic() if started is None else started
        bound = log.bind(
            repo=prepared.repo.path_with_namespace, project_id=prepared.repo.project_id
        )
        try:
            result = await self._llm.complete(prepared.system, prepared.user)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._failed(prepared.repo, exc, _Progress(sha=prepared.sha), bound, started)
        return await self.finalize(prepared, result, started=started)

    async def finalize(
        self, prepared: PreparedRequest, result: LLMResult, *, started: float | None = None
    ) -> RepoResult:
        started = time.monotonic() if started is None else started
        progress = _Progress(sha=prepared.sha)
        progress.add(result)
        bound = log.bind(
            repo=prepared.repo.path_with_namespace, project_id=prepared.repo.project_id
        )
        try:
            outcome = await self._finalize(prepared, result, progress, bound)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._failed(prepared.repo, exc, progress, bound, started)
        return self._done(prepared.repo, outcome, progress, started, bound)

    def request_body(self, prepared: PreparedRequest, *, for_batch: bool) -> dict[str, Any]:
        return build_body(self._settings.llm, prepared.system, prepared.user, for_batch=for_batch)

    def rebuild(self, job: PendingJob) -> PreparedRequest:
        return PreparedRequest(
            repo=job.repo,
            mode=Outcome(job.mode),
            sha=job.sha,
            from_sha=job.from_sha,
            system="",
            user="",
            languages=job.languages,
            skill_hash=job.skill_hash,
            model_hash=job.model_hash,
        )

    def stale_reason(self, prepared: PreparedRequest) -> str | None:
        current = self._store.get(prepared.repo.project_id)
        if (
            current is not None
            and current.last_sha == prepared.sha
            and current.last_status in OK_STATUSES
        ):
            return "already published"
        if (current.last_sha if current else None) != prepared.from_sha:
            return "repo state changed since submit"
        if prepared.skill_hash != self._skill.hash:
            return "skill changed"
        if prepared.model_hash != self._llm.fingerprint():
            return "model changed"
        return None

    def _result(
        self,
        repo: Repo,
        outcome: Outcome,
        progress: _Progress,
        started: float,
        error: str | None = None,
    ) -> RepoResult:
        return RepoResult(
            repo=repo,
            outcome=outcome,
            sha=progress.sha,
            prompt_tokens=progress.prompt_tokens,
            completion_tokens=progress.completion_tokens,
            cost_usd=progress.cost_usd,
            error=error,
            duration_s=round(time.monotonic() - started, 2),
        )

    def _done(
        self,
        repo: Repo,
        outcome: Outcome,
        progress: _Progress,
        started: float,
        bound: Any,
    ) -> RepoResult:
        bound.info(
            "repo_done",
            outcome=outcome.value,
            sha=(progress.sha or "")[:12],
            prompt_tokens=progress.prompt_tokens,
            completion_tokens=progress.completion_tokens,
            cost_usd=round(progress.cost_usd, 6),
            seconds=round(time.monotonic() - started, 2),
        )
        return self._result(repo, outcome, progress, started)

    def _failed(
        self,
        repo: Repo,
        exc: Exception,
        progress: _Progress,
        bound: Any,
        started: float,
    ) -> RepoResult:
        message = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
        bound.error("repo_failed", error=message, exc_info=not isinstance(exc, VyasaError))
        self._record_error(repo, message, progress, bound)
        return self._result(repo, Outcome.ERROR, progress, started, message)

    def _record_error(self, repo: Repo, message: str, progress: _Progress, bound: Any) -> None:
        try:
            base = self._store.get(repo.project_id) or _blank_state(repo)
            self._store.save(
                replace(
                    _with_usage(base, progress),
                    last_status="error",
                    last_error=message,
                )
            )
        except Exception as exc:
            bound.error("state_save_failed", error=str(exc))

    async def _prepare(
        self, repo: Repo, progress: _Progress, bound: Any
    ) -> Outcome | PreparedRequest:
        head = await self._gitlab.get_head_commit(repo)
        if head is None or not head.get("id"):
            bound.info("repo_skipped", reason="no default branch or commits")
            return Outcome.SKIPPED
        sha = str(head["id"])
        progress.sha = sha

        state = self._store.get(repo.project_id)
        same_config = (
            state is not None
            and state.skill_hash == self._skill.hash
            and state.model_hash == self._llm.fingerprint()
        )
        if (
            state is not None
            and same_config
            and not state.refresh_requested
            and state.last_sha == sha
            and state.last_status in OK_STATUSES
        ):
            bound.info("repo_skipped", reason="unchanged", sha=sha[:12])
            return Outcome.SKIPPED

        changes: ChangeSet | None = None
        blocker = self._incremental_blocker(state, same_config, sha)
        if blocker is None and state is not None:
            changes = await self._changes(repo, state, sha, bound)
            if changes is not None and not changes.changed_files:
                bound.info("repo_no_changes", reason="only ignored files changed")
                return self._finish_no_changes(repo, state, sha, progress, bump=False)
        elif blocker is not None:
            bound.info("repo_full_refresh", reason=blocker)

        workdir = self._settings.state.work_dir / f"{repo.project_id}-{sha[:12]}"
        remove_tree(workdir)
        try:
            return await self._build(repo, head, sha, state, changes, workdir, bound)
        finally:
            remove_tree(workdir)

    def _incremental_blocker(
        self, state: RepoState | None, same_config: bool, sha: str
    ) -> str | None:
        cfg = self._settings.incremental
        if not cfg.enabled:
            return "incremental disabled"
        if state is None or not state.sections or not state.last_sha:
            return "no previous summary"
        if not same_config:
            return "skill or model changed"
        if state.refresh_requested:
            return "refresh requested"
        if state.last_sha == sha:
            return "previous attempt failed at this sha"
        if state.incremental_count >= cfg.full_refresh_every:
            return "full refresh interval reached"
        if not _within(state.last_full_at, timedelta(days=cfg.full_refresh_max_age_days)):
            return "last full run too old"
        return None

    async def _changes(
        self, repo: Repo, state: RepoState, sha: str, bound: Any
    ) -> ChangeSet | None:
        cfg = self._settings.incremental
        try:
            changes = await self._gitlab.compare(
                repo, state.last_sha or "", sha, ignore=self._ignore
            )
        except GitLabError as exc:
            bound.info("repo_full_refresh", reason="compare failed", error=str(exc))
            return None
        if changes.truncated:
            bound.info("repo_full_refresh", reason="compare truncated")
            return None
        if changes.diff_tokens > cfg.max_diff_tokens:
            bound.info(
                "repo_full_refresh", reason="diff too large", diff_tokens=changes.diff_tokens
            )
            return None
        return changes

    def _count_files(self, root: Path) -> int:
        walk = walk_repo(root, self._ignore, self._settings.digest.max_file_bytes)
        return len(walk.entries)

    async def _build(
        self,
        repo: Repo,
        head: dict[str, Any],
        sha: str,
        state: RepoState | None,
        changes: ChangeSet | None,
        workdir: Path,
        bound: Any,
    ) -> PreparedRequest:
        settings = self._settings
        started = time.monotonic()
        await clone_repo(repo, workdir, settings.gitlab, self._ignore, sha=sha)
        bound.info("repo_cloned", seconds=round(time.monotonic() - started, 2))
        languages = await self._gitlab.get_languages(repo)

        if changes is not None:
            walked = await asyncio.to_thread(self._count_files, workdir)
            ratio = len(changes.changed_files) / max(1, walked)
            if ratio > settings.incremental.max_changed_files_ratio:
                bound.info("repo_full_refresh", reason="too many changed files", ratio=ratio)
                changes = None

        if changes is None:
            digest = await asyncio.to_thread(
                build_full_digest,
                workdir,
                repo,
                settings.digest,
                self._ignore,
                head_commit=head,
                languages=languages,
            )
            previous = (
                state.sections if state and settings.incremental.feed_previous_on_full else None
            )
            system, user = build_full_messages(self._skill, repo, digest, previous or None)
            mode = Outcome.FULL
        else:
            digest = await asyncio.to_thread(
                build_incremental_digest,
                workdir,
                repo,
                changes,
                settings.digest,
                self._ignore,
                budget=settings.digest.input_token_budget,
                head_commit=head,
                languages=languages,
            )
            assert state is not None
            system, user = build_update_messages(self._skill, repo, state.sections, digest)
            mode = Outcome.INCREMENTAL

        bound.info(
            "digest_built",
            mode=mode.value,
            tokens=digest.token_count,
            files=digest.files_included,
            truncated=digest.truncated,
        )
        return PreparedRequest(
            repo=repo,
            mode=mode,
            sha=sha,
            from_sha=state.last_sha if state else None,
            system=system,
            user=user,
            languages=languages,
            skill_hash=self._skill.hash,
            model_hash=self._llm.fingerprint(),
            digest_tokens=digest.token_count,
            digest_files=digest.files_included,
            digest_truncated=digest.truncated,
        )

    async def _finalize(
        self,
        prepared: PreparedRequest,
        result: LLMResult,
        progress: _Progress,
        bound: Any,
    ) -> Outcome:
        repo = prepared.repo
        sha = prepared.sha
        mode = prepared.mode
        state = self._store.get(repo.project_id)

        if mode is Outcome.FULL:
            parsed = parse_sections(result.content)
            if len(parsed) * 2 < len(SECTIONS):
                bound.error(
                    "llm_output_unparsed",
                    parsed=len(parsed),
                    preview=result.content[:LOG_PREVIEW_CHARS],
                )
                raise LLMError(f"LLM output had {len(parsed)} of {len(SECTIONS)} sections")
            sections = {s.key: parsed.get(s.key, UNKNOWN_SECTION) for s in SECTIONS}
        else:
            updates = parse_sections(result.content)
            if not updates:
                if is_no_changes(result.content):
                    return self._finish_no_changes(repo, state, sha, progress, bump=True)
                bound.error("llm_output_unparsed", preview=result.content[:LOG_PREVIEW_CHARS])
                raise LLMError("incremental LLM output contained no known sections")
            assert state is not None
            sections = merge_sections(state.sections, updates)

        await self._publish(repo, state, sha, mode, sections, prepared.languages, progress, bound)
        return mode

    async def _publish(
        self,
        repo: Repo,
        state: RepoState | None,
        sha: str,
        mode: Outcome,
        sections: dict[str, str],
        languages: dict[str, float],
        progress: _Progress,
        bound: Any,
    ) -> None:
        files = {
            f"{s.key}.md": render_section(s.key, sections.get(s.key, UNKNOWN_SECTION), repo, sha)
            for s in SECTIONS
        }
        uri = await self._ov.upload_repo_docs(
            repo,
            files,
            tags=self._tags(repo, sha, languages),
            reason=f"Vyasa ingest of {repo.web_url} @ {sha[:12]}",
        )
        now = _now()
        full = mode is Outcome.FULL
        base = state or _blank_state(repo)
        saved = replace(
            _with_usage(base, progress),
            last_sha=sha,
            skill_hash=self._skill.hash,
            model_hash=self._llm.fingerprint(),
            sections={**sections},
            last_full_at=now if full else base.last_full_at,
            incremental_count=0 if full else base.incremental_count + 1,
            last_ingested_at=now,
            last_status="ok",
            last_error=None,
            ov_uri=uri,
        )
        self._store.save(saved)
        if full:
            self._store.clear_refresh(repo.project_id)
        bound.info("repo_published", mode=mode.value, uri=uri, files=len(files))

    def _finish_no_changes(
        self,
        repo: Repo,
        state: RepoState | None,
        sha: str,
        progress: _Progress,
        *,
        bump: bool,
    ) -> Outcome:
        base = state or _blank_state(repo)
        self._store.save(
            replace(
                _with_usage(base, progress),
                last_sha=sha,
                last_status="no_changes",
                last_error=None,
                last_ingested_at=_now(),
                incremental_count=base.incremental_count + (1 if bump else 0),
            )
        )
        return Outcome.NO_CHANGES

    def _tags(self, repo: Repo, sha: str, languages: dict[str, float]) -> list[str]:
        pairs = [
            ("source", "gitlab"),
            ("repo", repo.path_with_namespace),
            ("group", repo.group_path),
            ("project_id", str(repo.project_id)),
            ("sha", sha[:12]),
        ]
        if languages:
            pairs.append(("lang", max(languages, key=lambda name: languages[name])))
        return [f"{key}={_tag_value(value)}" for key, value in pairs if value]
