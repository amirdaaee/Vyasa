import asyncio
import fnmatch
from typing import Any
from urllib.parse import quote

import httpx

from vyasa.config import GitLabSettings
from vyasa.errors import GitLabError
from vyasa.log import get_logger
from vyasa.models import ChangeSet, Repo
from vyasa.repos.ignore import IgnoreMatcher

MAX_RETRIES = 4
RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 60.0
PAGE_SIZE = 100
_COMMIT_FIELDS = ("id", "short_id", "title", "message", "author_name", "committed_date")

log = get_logger(__name__)


class GitLabClient:
    def __init__(self, settings: GitLabSettings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._api = settings.url.rstrip("/") + "/api/v4"
        self._headers = {"PRIVATE-TOKEN": settings.token()}
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout)
        self.last_discovery_complete = False

    async def __aenter__(self) -> "GitLabClient":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def discover(self) -> list[Repo]:
        settings = self._settings
        sources = [("group", g) for g in settings.groups] + [("repo", r) for r in settings.repos]
        self.last_discovery_complete = False
        failures = 0
        found: list[Repo] = []
        for kind, target in sources:
            try:
                if kind == "group":
                    found.extend(await self.list_group_projects(target))
                else:
                    found.append(await self.get_project(target))
            except GitLabError as exc:
                failures += 1
                log.error(
                    "gitlab discovery source failed", kind=kind, target=target, error=str(exc)
                )
        if sources and failures == len(sources):
            raise GitLabError("all GitLab discovery sources failed")

        self.last_discovery_complete = failures == 0
        seen: set[int] = set()
        kept: list[Repo] = []
        for repo in found:
            if repo.project_id in seen:
                continue
            seen.add(repo.project_id)
            if self._is_eligible(repo):
                kept.append(repo)
        log.info(
            "gitlab discovery complete",
            found=len(found),
            unique=len(seen),
            kept=len(kept),
            failed_sources=failures,
        )
        return kept

    def _is_eligible(self, repo: Repo) -> bool:
        settings = self._settings
        if settings.skip_archived and repo.archived:
            return False
        if settings.skip_forks and repo.forked:
            return False
        if settings.skip_empty and repo.empty_repo:
            return False
        return not any(
            fnmatch.fnmatch(repo.path_with_namespace, pattern) for pattern in settings.exclude_repos
        )

    async def list_group_projects(self, group_path: str) -> list[Repo]:
        url = f"{self._api}/groups/{quote(group_path, safe='')}/projects"
        params = {"include_subgroups": "true", "with_shared": "false", "per_page": str(PAGE_SIZE)}
        if self._settings.skip_archived:
            params["archived"] = "false"
        keyset = {"pagination": "keyset", "order_by": "id", "sort": "asc"}

        repos: list[Repo] = []
        resp = _ensure_ok(await self._send(url, {**params, **keyset}), url)
        while True:
            repos.extend(_repo_from_json(item) for item in resp.json())
            next_link = resp.links.get("next")
            if next_link:
                resp = _ensure_ok(await self._send(next_link["url"]), next_link["url"])
                continue
            next_page = resp.headers.get("x-next-page")
            if next_page:
                resp = _ensure_ok(await self._send(url, {**params, "page": next_page}), url)
                continue
            return repos

    async def current_user(self) -> str:
        url = f"{self._api}/user"
        data = _ensure_ok(await self._send(url), url).json()
        return str(data.get("username") or "unknown")

    async def get_project(self, path: str) -> Repo:
        url = f"{self._api}/projects/{quote(path, safe='')}"
        return _repo_from_json(_ensure_ok(await self._send(url), url).json())

    async def get_head_commit(self, repo: Repo) -> dict[str, Any] | None:
        if repo.default_branch is None:
            return None
        branch = quote(repo.default_branch, safe="")
        url = f"{self._api}/projects/{repo.project_id}/repository/branches/{branch}"
        resp = await self._send(url)
        if resp.status_code == 404:
            return None
        commit = _ensure_ok(resp, url).json()["commit"]
        return {key: commit.get(key) for key in _COMMIT_FIELDS}

    async def get_languages(self, repo: Repo) -> dict[str, float]:
        url = f"{self._api}/projects/{repo.project_id}/languages"
        try:
            return {k: float(v) for k, v in _ensure_ok(await self._send(url), url).json().items()}
        except GitLabError as exc:
            log.warning(
                "gitlab languages unavailable", project=repo.path_with_namespace, error=str(exc)
            )
            return {}

    async def compare(
        self,
        repo: Repo,
        from_sha: str,
        to_sha: str,
        ignore: IgnoreMatcher | None = None,
        max_diff_chars: int = 400_000,
    ) -> ChangeSet:
        # straight=true requests a two-dot comparison (tree of from vs tree of to). The default
        # three-dot form diffs against the merge base, which misses changes when history was
        # rewritten or diverged; the digest needs the direct tree-to-tree difference.
        url = f"{self._api}/projects/{repo.project_id}/repository/compare"
        resp = await self._send(url, {"from": from_sha, "to": to_sha, "straight": "true"})
        if resp.status_code in (400, 404):
            raise GitLabError(
                f"cannot compare {repo.path_with_namespace}: {from_sha[:12]} or {to_sha[:12]} "
                f"unknown to GitLab (HTTP {resp.status_code})"
            )
        data = _ensure_ok(resp, url).json()

        changed: list[str] = []
        added: list[str] = []
        deleted: list[str] = []
        renamed: list[tuple[str, str]] = []
        parts: list[str] = []
        truncated = bool(data.get("compare_timeout"))

        for diff in data.get("diffs") or []:
            old = diff.get("old_path") or diff.get("new_path") or ""
            new = diff.get("new_path") or old
            old_ok = not _ignored(ignore, old)
            new_ok = not _ignored(ignore, new)
            if not old_ok and not new_ok:
                continue

            if new_ok:
                changed.append(new)
            elif old_ok:
                changed.append(old)
            if old_ok and (diff.get("deleted_file") or not new_ok):
                deleted.append(old)
            if old_ok and new_ok and diff.get("renamed_file"):
                renamed.append((old, new))
            elif new_ok and (diff.get("new_file") or not old_ok):
                added.append(new)
            if not new_ok:
                continue

            body = diff.get("diff") or ""
            modified = not (
                diff.get("new_file") or diff.get("deleted_file") or diff.get("renamed_file")
            )
            if diff.get("too_large") or diff.get("collapsed") or (modified and not body):
                truncated = True
            parts.append(f"--- a/{old}\n+++ b/{new}\n{body}\n")

        diff_text = "".join(parts)
        if len(diff_text) > max_diff_chars:
            diff_text = diff_text[:max_diff_chars]
            truncated = True

        return ChangeSet(
            from_sha=from_sha,
            to_sha=to_sha,
            changed_files=changed,
            added=added,
            deleted=deleted,
            renamed=renamed,
            diff_text=diff_text,
            diff_tokens=len(diff_text) // 4,
            truncated=truncated,
        )

    async def _send(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        delay = RETRY_BASE_DELAY
        attempt = 0
        while True:
            try:
                resp = await self._client.get(url, params=params, headers=self._headers)
            except httpx.TransportError as exc:
                if attempt >= MAX_RETRIES:
                    raise GitLabError(
                        f"GitLab GET {_display(url)} failed: {type(exc).__name__}"
                    ) from exc
                wait = delay
                reason = type(exc).__name__
            else:
                if attempt >= MAX_RETRIES or not _retryable(resp.status_code):
                    return resp
                wait = _retry_after(resp) or delay
                reason = f"HTTP {resp.status_code}"
            attempt += 1
            log.warning(
                "gitlab request retrying", url=_display(url), reason=reason, attempt=attempt
            )
            await asyncio.sleep(wait)
            delay = min(delay * 2, RETRY_MAX_DELAY)


def _ignored(ignore: IgnoreMatcher | None, path: str) -> bool:
    return ignore is not None and ignore.matches(path)


def _display(url: str) -> str:
    return url.split("?", 1)[0]


def _retryable(status: int) -> bool:
    return status == 429 or status >= 500


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    if value is None:
        return None
    try:
        return min(max(float(value), 0.0), RETRY_MAX_DELAY)
    except ValueError:
        return None


def _ensure_ok(resp: httpx.Response, url: str) -> httpx.Response:
    if not resp.is_success:
        raise GitLabError(f"GitLab GET {_display(url)} failed with HTTP {resp.status_code}")
    return resp


def _repo_from_json(data: dict[str, Any]) -> Repo:
    path = data["path_with_namespace"]
    return Repo(
        project_id=int(data["id"]),
        path_with_namespace=path,
        name=data.get("name") or path.rsplit("/", 1)[-1],
        default_branch=data.get("default_branch"),
        http_url_to_repo=data["http_url_to_repo"],
        web_url=data["web_url"],
        description=data.get("description"),
        topics=list(data.get("topics") or data.get("tag_list") or []),
        archived=bool(data.get("archived", False)),
        forked="forked_from_project" in data,
        empty_repo=bool(data.get("empty_repo", False)),
        last_activity_at=data.get("last_activity_at"),
    )
