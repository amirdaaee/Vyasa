import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Self

import httpx

from vyasa.config import LLMSettings
from vyasa.errors import LLMError
from vyasa.llm.client import (
    ERROR_BODY_LIMIT,
    _parse_retry_after,
    backoff_delay,
    parse_completion,
    request_headers,
)
from vyasa.log import get_logger
from vyasa.models import LLMResult

ENDPOINT = "/v1/chat/completions"
COMPLETION_WINDOW = "24h"
RESULTS_PAGE_LIMIT = 500

log = get_logger(__name__)


class BatchTooLargeError(LLMError):
    """The batch was rejected for size or request count; the caller should split it."""


class BatchCreditError(LLMError):
    """The account cannot pay for a batch; only adding credit or waiting helps."""


@dataclass(slots=True)
class BatchStatus:
    batch_id: str
    status: str
    error: str | None
    cost_usd: float | None
    prompt_tokens: int
    completion_tokens: int


@dataclass(slots=True)
class BatchResult:
    custom_id: str
    result: LLMResult | None = None
    error: str | None = None


def request_row_bytes(custom_id: str, body: dict[str, Any]) -> int:
    return len(json.dumps({"custom_id": custom_id, "body": body}).encode("utf-8")) + 1


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError(f"batch API returned non-JSON response: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("batch API returned an unexpected response shape")
    return data


def _error_message(error: Any) -> str | None:
    if not error:
        return None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


def _http_failure(context: str, response: httpx.Response) -> str:
    return f"{context} failed with HTTP {response.status_code}: {response.text[:ERROR_BODY_LIMIT]}"


class OpenRouterBatchClient:
    def __init__(self, settings: LLMSettings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def submit(self, requests: list[tuple[str, dict[str, Any]]]) -> str:
        content = self._envelope(requests)
        headers = {"Content-Type": "application/json"}
        response = await self._send(
            "POST", "/batches", content=content, headers=headers, idempotent=False
        )
        if response.status_code == 413:
            raise BatchTooLargeError(_http_failure("batch submit", response))
        if response.status_code == 402:
            raise BatchCreditError(
                "OpenRouter batch submit needs more credit (HTTP 402): "
                f"{response.text[:ERROR_BODY_LIMIT]}"
            )
        if response.status_code >= 400:
            raise LLMError(_http_failure("batch submit", response))
        data = _json_object(response)
        message = _error_message(data.get("error"))
        if message or data.get("status") == "failed":
            raise LLMError(f"batch submit was rejected: {message or data.get('status')}")
        batch_id = data.get("id")
        if not batch_id:
            raise LLMError("batch submit returned no batch id")
        return str(batch_id)

    async def get(self, batch_id: str) -> BatchStatus:
        response = await self._send("GET", f"/batches/{batch_id}")
        if response.status_code >= 400:
            raise LLMError(_http_failure("batch status", response))
        data = _json_object(response)
        usage = data.get("usage") or {}
        cost = usage.get("cost")
        return BatchStatus(
            batch_id=str(data.get("id") or batch_id),
            status=str(data.get("status") or ""),
            error=_error_message(data.get("error")),
            cost_usd=float(cost) if cost is not None else None,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )

    async def iter_results(self, batch_id: str) -> AsyncIterator[BatchResult]:
        cursor: str | None = None
        while True:
            params: dict[str, str | int] = {"limit": RESULTS_PAGE_LIMIT}
            if cursor is not None:
                params["cursor"] = cursor
            response = await self._send(
                "GET", f"/batches/{batch_id}/results", params=params, retry_conflict=True
            )
            if response.status_code >= 400:
                raise LLMError(_http_failure("batch results", response))
            page = _json_object(response)
            for row in page.get("data") or []:
                yield self._row(row)
            next_cursor = page.get("next_cursor")
            if not page.get("has_more") or not next_cursor:
                return
            cursor = str(next_cursor)

    async def cancel(self, batch_id: str) -> bool:
        response = await self._send("POST", f"/batches/{batch_id}/cancel")
        if response.status_code < 400:
            return True
        if response.status_code in (403, 404, 409):
            log.warning("batch_cancel_unavailable", batch_id=batch_id, status=response.status_code)
            return False
        raise LLMError(_http_failure("batch cancel", response))

    async def delete(self, batch_id: str) -> None:
        response = await self._send("DELETE", f"/batches/{batch_id}")
        if response.status_code >= 400 and response.status_code != 404:
            raise LLMError(_http_failure("batch delete", response))

    def _envelope(self, requests: list[tuple[str, dict[str, Any]]]) -> bytes:
        s = self._settings
        head: dict[str, Any] = {"endpoint": ENDPOINT, "model": s.model}
        if s.batch.provider_only:
            head["provider"] = {"only": list(s.batch.provider_only)}
        head["completion_window"] = COMPLETION_WINDOW
        rows = [{"custom_id": cid, "body": body} for cid, body in requests]
        prefix = json.dumps(head)[:-1]
        return (prefix + ',"requests":' + json.dumps(rows) + "}").encode("utf-8")

    def _row(self, row: dict[str, Any]) -> BatchResult:
        custom_id = str(row.get("custom_id") or "")
        response = row.get("response")
        if row.get("error") or not isinstance(response, dict):
            message = _error_message(row.get("error")) or "no response"
            return BatchResult(custom_id=custom_id, error=message)
        body = response.get("body")
        if response.get("status_code") != 200 or not isinstance(body, dict):
            return BatchResult(custom_id=custom_id, error=f"HTTP {response.get('status_code')}")
        try:
            result = parse_completion(body, self._settings)
        except LLMError as exc:
            return BatchResult(custom_id=custom_id, error=str(exc))
        return BatchResult(custom_id=custom_id, result=result)

    async def _send(
        self,
        method: str,
        path: str,
        *,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        idempotent: bool = True,
        retry_conflict: bool = False,
    ) -> httpx.Response:
        s = self._settings
        url = f"{s.base_url.rstrip('/')}{path}"
        merged = {**request_headers(s, s.api_key()), **(headers or {})}
        attempts = s.max_retries + 1
        reason = ""
        for attempt in range(attempts):
            retry_after: float | None = None
            try:
                response = await self._client.request(
                    method, url, content=content, headers=merged, params=params
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                retryable = (
                    status == 429
                    or (idempotent and status >= 500)
                    or (retry_conflict and status == 409)
                )
                if not retryable:
                    return response
                reason = f"HTTP {status}"
                retry_after = _parse_retry_after(response.headers.get("retry-after"))
            if attempt + 1 < attempts:
                delay = backoff_delay(attempt, retry_after)
                log.warning(
                    "batch_request_retry",
                    method=method,
                    path=path,
                    attempt=attempt + 1,
                    max_attempts=attempts,
                    reason=reason,
                    delay_seconds=round(delay, 2),
                )
                await asyncio.sleep(delay)
        raise LLMError(f"batch {method} {path} failed after {attempts} attempts: {reason}")
