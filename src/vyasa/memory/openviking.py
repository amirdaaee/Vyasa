"""OpenViking HTTP client used to publish per-repo section files.

Upload layout, resolved from the SDK source (sdk/python/openviking_sdk/uploads.py and client.py):
a local directory is zipped with entries relative to that directory (no wrapper folder), sent to
POST /api/v1/resources/temp_upload as multipart field ``file`` (plus ``upload_mode``), and then
referenced by ``temp_file_id`` in POST /api/v1/resources together with ``to``. This module builds
the same layout in memory: every section file is a root-level zip entry, so the files land
directly under the repo URI.

Uncertainty: the SDK never wraps the archive, so we assume the server imports zip root entries
straight into ``to``. The resources reference page was not reachable while this was written; the
request field names come from the SDK's AddResourceOptions and the API overview.
"""

import asyncio
import io
import re
import time
import zipfile
from typing import Any

import httpx

from vyasa.config import OpenVikingSettings
from vyasa.errors import OpenVikingError
from vyasa.models import Repo

_RETRY_STATUSES = frozenset({409, 429, 502, 503, 504})
_MAX_ATTEMPTS = 5
_BACKOFF_BASE = 0.5
_BACKOFF_CAP = 10.0
_FAILED_TASK_STATES = frozenset({"failed", "cancelled"})
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_segment(name: str) -> str:
    segment = _UNSAFE_CHARS.sub("-", name)
    return segment if segment.strip(".") else "-"


def _zip_files(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            if name in {"", ".", ".."} or "/" in name or "\\" in name:
                raise ValueError(f"invalid section file name: {name!r}")
            archive.writestr(name, files[name].encode("utf-8"))
    return buffer.getvalue()


class OpenVikingClient:
    def __init__(
        self, settings: OpenVikingSettings, client: httpx.AsyncClient | None = None
    ) -> None:
        self._settings = settings
        self._base_url = settings.url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient()

    async def __aenter__(self) -> "OpenVikingClient":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> bool:
        try:
            response = await self._client.get(
                f"{self._base_url}/health",
                headers=self._headers(),
                timeout=self._settings.request_timeout,
            )
        except httpx.HTTPError:
            return False
        return response.is_success

    def repo_uri(self, repo: Repo) -> str:
        segments = [_safe_segment(part) for part in repo.path_with_namespace.split("/") if part]
        return "/".join([self._settings.prefix.rstrip("/"), *segments])

    async def upload_repo_docs(
        self,
        repo: Repo,
        files: dict[str, str],
        *,
        tags: list[str],
        reason: str = "",
        instruction: str = "",
    ) -> str:
        if not files:
            raise ValueError("no section files to upload")

        target = self.repo_uri(repo)
        temp_file_id = await self._upload_archive(_zip_files(files), f"{repo.slug}.zip")

        body: dict[str, Any] = {
            "temp_file_id": temp_file_id,
            "to": target,
            "create_parent": True,
            "processing_mode": self._settings.ov_processing_mode,
            "tags": tags,
            "preserve_structure": True,
            "source_name": repo.slug,
            "wait": False,
        }
        if reason:
            body["reason"] = reason
        if instruction:
            body["instruction"] = instruction

        result = await self._request("POST", "/api/v1/resources", json=body)
        if not isinstance(result, dict):
            raise OpenVikingError(f"resource import for {target} returned no result")
        task_id = result.get("task_id")
        if task_id:
            await self.wait_task(str(task_id))
        return str(result.get("root_uri") or target)

    async def wait_task(self, task_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self._settings.task_timeout
        while True:
            task = await self._request("GET", f"/api/v1/tasks/{task_id}") or {}
            status = task.get("status")
            if status == "completed":
                return task
            if status in _FAILED_TASK_STATES:
                detail = task.get("error") or task.get("message") or "no details"
                raise OpenVikingError(f"task {task_id} {status}: {detail}")
            if time.monotonic() >= deadline:
                raise OpenVikingError(
                    f"task {task_id} not completed after {self._settings.task_timeout}s "
                    f"(last status: {status})"
                )
            await asyncio.sleep(self._settings.task_poll_interval)

    async def delete_uri(self, uri: str) -> None:
        response = await self._send(
            "DELETE",
            "/api/v1/resources",
            params={"uri": uri, "recursive": "true", "wait": "true"},
        )
        if response.status_code == 404:
            return
        self._result("DELETE", "/api/v1/resources", response)

    async def read(self, uri: str) -> str | None:
        response = await self._send("GET", "/api/v1/content/read", params={"uri": uri})
        if response.status_code == 404:
            return None
        content = self._result("GET", "/api/v1/content/read", response)
        return "" if content is None else str(content)

    async def list_children(self, uri: str) -> list[str]:
        response = await self._send("GET", "/api/v1/fs/ls", params={"uri": uri})
        if response.status_code == 404:
            return []
        entries = self._result("GET", "/api/v1/fs/ls", response) or []
        children: list[str] = []
        for entry in entries:
            child = entry if isinstance(entry, str) else _entry_uri(entry)
            if child:
                children.append(child)
        return children

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        api_key = self._settings.api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if self._settings.account:
            headers["X-OpenViking-Account"] = self._settings.account
        if self._settings.user:
            headers["X-OpenViking-User"] = self._settings.user
        return headers

    async def _upload_archive(self, archive: bytes, filename: str) -> str:
        result = await self._request(
            "POST",
            "/api/v1/resources/temp_upload",
            files={"file": (filename, archive, "application/zip")},
            data={"upload_mode": "local"},
        )
        temp_file_id = result.get("temp_file_id") if isinstance(result, dict) else None
        if not temp_file_id:
            raise OpenVikingError("temp_upload returned no temp_file_id")
        return str(temp_file_id)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: Any = None,
        files: dict[str, Any] | None = None,
        data: dict[str, str] | None = None,
    ) -> Any:
        response = await self._send(method, path, params=params, json=json, files=files, data=data)
        return self._result(method, path, response)

    async def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: Any = None,
        files: dict[str, Any] | None = None,
        data: dict[str, str] | None = None,
    ) -> httpx.Response:
        delay = _BACKOFF_BASE
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            last = attempt == _MAX_ATTEMPTS
            try:
                response = await self._client.request(
                    method,
                    f"{self._base_url}{path}",
                    params=params,
                    json=json,
                    files=files,
                    data=data,
                    headers=self._headers(),
                    timeout=self._settings.request_timeout,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if last:
                    raise OpenVikingError(
                        f"{method} {path} failed after {attempt} attempts: {type(exc).__name__}"
                    ) from exc
            else:
                if response.status_code not in _RETRY_STATUSES or last:
                    return response
            await asyncio.sleep(delay)
            delay = min(delay * 2, _BACKOFF_CAP)
        raise AssertionError("unreachable")

    @staticmethod
    def _result(method: str, path: str, response: httpx.Response) -> Any:
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            body = {}
        if response.is_success and body.get("status") != "error":
            return body.get("result")
        error = body.get("error") if isinstance(body.get("error"), dict) else {}
        code = error.get("code") or "HTTP_ERROR"
        message = error.get("message") or response.reason_phrase or "request failed"
        raise OpenVikingError(
            f"{method} {path} failed: {code} (HTTP {response.status_code}): {message}"
        )


def _entry_uri(entry: Any) -> str | None:
    if isinstance(entry, dict) and entry.get("uri"):
        return str(entry["uri"])
    return None
