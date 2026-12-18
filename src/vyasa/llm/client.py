import asyncio
import hashlib
import json
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Self

import httpx

from vyasa.config import LLMSettings
from vyasa.errors import LLMError
from vyasa.log import get_logger
from vyasa.models import LLMResult

log = get_logger(__name__)

OPENROUTER_DEFAULT_HEADERS = {
    "HTTP-Referer": "https://github.com/vyasa",
    "X-Title": "Vyasa",
}
RETRYABLE_STATUS = frozenset({408, 409, 425, 429})
ANTHROPIC_MODEL_PREFIX = "anthropic/"
BACKOFF_BASE = 1.0
BACKOFF_CAP = 60.0
RETRY_AFTER_CAP = 120.0
ERROR_BODY_LIMIT = 500


def _is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_STATUS or status >= 500


def _is_retryable_error_code(code: Any) -> bool:
    try:
        return _is_retryable_status(int(code))
    except (TypeError, ValueError):
        return False


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, min(float(value), RETRY_AFTER_CAP))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    seconds = (when - datetime.now(UTC)).total_seconds()
    return max(0.0, min(seconds, RETRY_AFTER_CAP))


def _uses_cache_control(model: str) -> bool:
    return model.startswith(ANTHROPIC_MODEL_PREFIX)


def _system_message(model: str, system: str) -> dict[str, Any]:
    if not _uses_cache_control(model):
        return {"role": "system", "content": system}
    return {
        "role": "system",
        "content": [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}},
        ],
    }


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif (
                isinstance(part, dict)
                and part.get("type") in (None, "text")
                and isinstance(part.get("text"), str)
            ):
                texts.append(part["text"])
        return "".join(texts)
    return str(content)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class LLMClient:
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

    def fingerprint(self) -> str:
        s = self._settings
        payload = {
            "model": s.model,
            "reasoning_effort": s.reasoning_effort,
            "reasoning_style": s.reasoning_style,
            "max_output_tokens": s.max_output_tokens,
            "temperature": s.temperature,
            "extra_body": s.extra_body,
        }
        encoded = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _reasoning_fields(self) -> dict[str, Any]:
        s = self._settings
        if s.reasoning_effort == "none":
            return {}
        if s.reasoning_style == "openrouter":
            return {"reasoning": {"effort": s.reasoning_effort}}
        return {"reasoning_effort": s.reasoning_effort}

    def _headers(self, api_key: str) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._settings.reasoning_style == "openrouter":
            headers.update(OPENROUTER_DEFAULT_HEADERS)
        extra = self._settings.extra_headers
        lowered = {k.lower() for k in extra}
        headers = {k: v for k, v in headers.items() if k.lower() not in lowered}
        headers.update(extra)
        headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_body(self, system: str, user: str) -> dict[str, Any]:
        s = self._settings
        body: dict[str, Any] = {
            "model": s.model,
            "messages": [
                _system_message(s.model, system),
                {"role": "user", "content": user},
            ],
            "max_tokens": s.max_output_tokens,
            "stream": False,
        }
        if s.temperature is not None:
            body["temperature"] = s.temperature
        body.update(self._reasoning_fields())
        if s.reasoning_style == "openrouter":
            body["usage"] = {"include": True}
        return _deep_merge(body, s.extra_body)

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return retry_after
        delay = min(BACKOFF_CAP, BACKOFF_BASE * (2**attempt))
        return delay + random.uniform(0, delay * 0.25)

    async def complete(self, system: str, user: str) -> LLMResult:
        s = self._settings
        url = f"{s.base_url.rstrip('/')}/chat/completions"
        headers = self._headers(s.api_key())
        body = self._build_body(system, user)
        attempts = s.max_retries + 1
        reason = ""

        for attempt in range(attempts):
            retry_after: float | None = None
            try:
                response = await self._client.post(url, json=body, headers=headers)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if status >= 400:
                    if not _is_retryable_status(status):
                        raise LLMError(self._http_error(status, response))
                    reason = f"HTTP {status}"
                    retry_after = _parse_retry_after(response.headers.get("retry-after"))
                else:
                    data = self._decode(response)
                    error = data.get("error")
                    if error is None:
                        return self._parse(data)
                    if not isinstance(error, dict) or not _is_retryable_error_code(
                        error.get("code")
                    ):
                        raise LLMError(f"LLM returned an error: {str(error)[:ERROR_BODY_LIMIT]}")
                    reason = f"error code {error.get('code')}: {str(error.get('message'))}"

            if attempt + 1 < attempts:
                delay = self._backoff(attempt, retry_after)
                log.warning(
                    "llm_request_retry",
                    attempt=attempt + 1,
                    max_attempts=attempts,
                    reason=reason,
                    delay_seconds=round(delay, 2),
                )
                await asyncio.sleep(delay)

        raise LLMError(f"LLM request failed after {attempts} attempts: {reason}")

    @staticmethod
    def _http_error(status: int, response: httpx.Response) -> str:
        body = response.text[:ERROR_BODY_LIMIT]
        return f"LLM request failed with HTTP {status}: {body}"

    @staticmethod
    def _decode(response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"LLM returned non-JSON response: {exc}") from exc
        if not isinstance(data, dict):
            raise LLMError("LLM returned an unexpected response shape")
        return data

    def _parse(self, data: dict[str, Any]) -> LLMResult:
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMError("LLM response contains no choices")
        choice = choices[0]
        message = choice.get("message") or {}
        content = _content_text(message.get("content"))
        model = str(data.get("model") or self._settings.model)

        if choice.get("finish_reason") == "length":
            log.warning(
                "llm_output_truncated",
                model=model,
                max_output_tokens=self._settings.max_output_tokens,
                hint="raise llm.max_output_tokens",
            )
        if not content.strip():
            raise LLMError("LLM returned empty content")

        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        cost = usage.get("cost")
        return LLMResult(
            content=content,
            model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=int(details.get("reasoning_tokens") or 0),
            cost_usd=float(cost) if cost is not None else None,
        )
