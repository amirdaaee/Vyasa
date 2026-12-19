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


def backoff_delay(attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return retry_after
    delay = min(BACKOFF_CAP, BACKOFF_BASE * (2**attempt))
    return delay + random.uniform(0, delay * 0.25)


def request_headers(settings: LLMSettings, api_key: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    if settings.reasoning_style == "openrouter":
        headers.update(OPENROUTER_DEFAULT_HEADERS)
    extra = settings.extra_headers
    lowered = {k.lower() for k in extra}
    headers = {k: v for k, v in headers.items() if k.lower() not in lowered}
    headers.update(extra)
    headers["Authorization"] = f"Bearer {api_key}"
    return headers


def reasoning_fields(settings: LLMSettings) -> dict[str, Any]:
    if settings.reasoning_style == "openai":
        if settings.reasoning_effort == "default":
            return {}
        return {"reasoning_effort": settings.reasoning_effort}
    reasoning: dict[str, Any] = {}
    if settings.reasoning_max_tokens is not None:
        reasoning["max_tokens"] = settings.reasoning_max_tokens
    elif settings.reasoning_effort != "default":
        reasoning["effort"] = settings.reasoning_effort
    if not reasoning:
        return {}
    if settings.reasoning_exclude:
        reasoning["exclude"] = True
    return {"reasoning": reasoning}


def build_body(
    settings: LLMSettings, system: str, user: str, *, for_batch: bool = False
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": settings.model,
        "messages": [
            _system_message(settings.model, system),
            {"role": "user", "content": user},
        ],
        "max_tokens": settings.max_output_tokens,
    }
    if not for_batch:
        body["stream"] = False
    if settings.temperature is not None:
        body["temperature"] = settings.temperature
    body.update(reasoning_fields(settings))
    if settings.reasoning_style == "openrouter":
        body["usage"] = {"include": True}
    return _deep_merge(body, settings.extra_body)


def parse_completion(data: dict[str, Any], settings: LLMSettings) -> LLMResult:
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise LLMError("LLM response contains no choices")
    choice = choices[0]
    message = choice.get("message") or {}
    content = _content_text(message.get("content"))
    model = str(data.get("model") or settings.model)
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)
    reasoning_tokens = int(details.get("reasoning_tokens") or 0)

    if choice.get("finish_reason") == "length":
        visible_tokens = max(0, completion_tokens - reasoning_tokens)
        log.warning(
            "llm_output_truncated",
            model=model,
            max_output_tokens=settings.max_output_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            visible_tokens=visible_tokens,
            hint="raise llm.max_output_tokens or lower llm.reasoning_effort",
        )
        if not content.strip():
            raise LLMError(
                "LLM hit max_output_tokens without visible content "
                f"(completion_tokens={completion_tokens}, reasoning_tokens={reasoning_tokens}, "
                f"max_output_tokens={settings.max_output_tokens}); raise llm.max_output_tokens "
                "or lower llm.reasoning_effort / llm.reasoning_max_tokens"
            )
    if not content.strip():
        raise LLMError("LLM returned empty content")

    cost = usage.get("cost")
    return LLMResult(
        content=content,
        model=model,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        cost_usd=float(cost) if cost is not None else None,
    )


class LLMClient:
    def __init__(self, settings: LLMSettings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout)
        if settings.reasoning_max_tokens is not None and "reasoning_effort" in (
            settings.model_fields_set
        ):
            log.warning(
                "reasoning_effort_ignored",
                reason="llm.reasoning_max_tokens is set; it takes precedence",
                reasoning_effort=settings.reasoning_effort,
            )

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
            "reasoning_max_tokens": s.reasoning_max_tokens,
            "reasoning_exclude": s.reasoning_exclude,
            "reasoning_style": s.reasoning_style,
            "max_output_tokens": s.max_output_tokens,
            "temperature": s.temperature,
            "extra_body": s.extra_body,
        }
        encoded = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    async def complete(self, system: str, user: str) -> LLMResult:
        return await self.complete_body(build_body(self._settings, system, user))

    async def complete_body(self, body: dict[str, Any]) -> LLMResult:
        s = self._settings
        url = f"{s.base_url.rstrip('/')}/chat/completions"
        headers = request_headers(s, s.api_key())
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
                        return parse_completion(data, s)
                    if not isinstance(error, dict) or not _is_retryable_error_code(
                        error.get("code")
                    ):
                        raise LLMError(f"LLM returned an error: {str(error)[:ERROR_BODY_LIMIT]}")
                    reason = f"error code {error.get('code')}: {str(error.get('message'))}"

            if attempt + 1 < attempts:
                delay = backoff_delay(attempt, retry_after)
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
