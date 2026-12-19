import json
from typing import Any

import httpx
import pytest
import respx
from structlog.testing import capture_logs

from vyasa.config import LLMSettings
from vyasa.errors import ConfigError, LLMError
from vyasa.llm import LLMClient
from vyasa.llm import client as llm_module

BASE = "https://llm.test/v1"
URL = f"{BASE}/chat/completions"


def ok_body(content: str = "# answer", **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "anthropic/claude-sonnet-4.5",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }
    body.update(extra)
    return body


def make_settings(**overrides: Any) -> LLMSettings:
    values: dict[str, Any] = {
        "base_url": BASE,
        "api_key_env": "LLM_API_KEY",
        "model": "openai/gpt-x",
        "max_retries": 2,
    }
    values.update(overrides)
    return LLMSettings(**values)


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret")
    return "sk-test-secret"


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(llm_module.asyncio, "sleep", fake_sleep)
    return delays


async def test_openrouter_low_body_shape() -> None:
    settings = make_settings(reasoning_effort="low", temperature=0.1, max_output_tokens=777)
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(settings) as client:
            await client.complete("SYSTEM", "USER")
        request = router.calls.last.request

    body = json.loads(request.content)
    assert body["model"] == "openai/gpt-x"
    assert body["messages"] == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "USER"},
    ]
    assert body["max_tokens"] == 777
    assert body["temperature"] == 0.1
    assert body["stream"] is False
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    assert "reasoning_effort" not in body
    assert body["usage"] == {"include": True}
    assert request.headers["authorization"] == "Bearer sk-test-secret"
    assert request.headers["http-referer"] == "https://github.com/vyasa"
    assert request.headers["x-title"] == "Vyasa"


async def test_openrouter_none_sends_effort_none() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(make_settings(reasoning_effort="none")) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["reasoning"] == {"effort": "none", "exclude": True}
    assert "reasoning_effort" not in body


async def test_openai_style_uses_reasoning_effort_and_no_openrouter_extras() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        settings = make_settings(reasoning_style="openai", reasoning_effort="high")
        async with LLMClient(settings) as client:
            await client.complete("S", "U")
        request = router.calls.last.request

    body = json.loads(request.content)
    assert body["reasoning_effort"] == "high"
    assert "reasoning" not in body
    assert "usage" not in body
    assert "http-referer" not in request.headers
    assert "x-title" not in request.headers


async def test_openai_style_sends_none_as_is() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        settings = make_settings(reasoning_style="openai", reasoning_effort="none")
        async with LLMClient(settings) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["reasoning_effort"] == "none"
    assert "reasoning" not in body


async def test_temperature_omitted_when_none() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(make_settings(temperature=None)) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert "temperature" not in body


async def test_anthropic_model_gets_cache_control_on_system() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(make_settings(model="anthropic/claude-haiku-4.5")) as client:
            await client.complete("STATIC SKILL", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["messages"][0] == {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "STATIC SKILL",
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }
    assert body["messages"][1] == {"role": "user", "content": "U"}


async def test_non_anthropic_model_keeps_plain_system_string() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(make_settings(model="openai/gpt-x")) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["messages"][0] == {"role": "system", "content": "S"}


async def test_extra_body_deep_merges_last() -> None:
    settings = make_settings(
        reasoning_effort="low",
        max_output_tokens=100,
        extra_body={
            "usage": {"foo": 1},
            "max_tokens": 5,
            "provider": {"order": ["Azure"]},
        },
    )
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(settings) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["usage"] == {"include": True, "foo": 1}
    assert body["max_tokens"] == 5
    assert body["provider"] == {"order": ["Azure"]}
    assert body["reasoning"] == {"effort": "low", "exclude": True}


async def test_extra_headers_override_defaults() -> None:
    settings = make_settings(extra_headers={"X-Title": "Custom", "X-Trace": "1"})
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(settings) as client:
            await client.complete("S", "U")
        request = router.calls.last.request

    assert request.headers["x-title"] == "Custom"
    assert request.headers["x-trace"] == "1"
    assert request.headers["http-referer"] == "https://github.com/vyasa"


async def test_base_url_trailing_slash_is_normalised() -> None:
    settings = make_settings(base_url=f"{BASE}/")
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(settings) as client:
            result = await client.complete("S", "U")

    assert result.content == "# answer"


async def test_retries_429_then_succeeds(no_sleep: list[float]) -> None:
    with respx.mock() as router:
        router.post(URL).mock(
            side_effect=[httpx.Response(429), httpx.Response(200, json=ok_body("done"))]
        )
        async with LLMClient(make_settings()) as client:
            result = await client.complete("S", "U")

    assert result.content == "done"
    assert len(no_sleep) == 1
    assert no_sleep[0] > 0


async def test_retry_after_header_is_honored(no_sleep: list[float]) -> None:
    with respx.mock() as router:
        router.post(URL).mock(
            side_effect=[
                httpx.Response(503, headers={"Retry-After": "7"}),
                httpx.Response(200, json=ok_body()),
            ]
        )
        async with LLMClient(make_settings()) as client:
            await client.complete("S", "U")

    assert no_sleep == [7.0]


async def test_retries_server_error_and_timeout(no_sleep: list[float]) -> None:
    with respx.mock() as router:
        router.post(URL).mock(
            side_effect=[
                httpx.ReadTimeout("slow"),
                httpx.Response(502),
                httpx.Response(200, json=ok_body("third time")),
            ]
        )
        async with LLMClient(make_settings(max_retries=3)) as client:
            result = await client.complete("S", "U")

    assert result.content == "third time"
    assert len(no_sleep) == 2


async def test_retryable_error_object_in_200_is_retried(no_sleep: list[float]) -> None:
    rate_limited = {"error": {"code": 429, "message": "rate limited"}}
    with respx.mock() as router:
        router.post(URL).mock(
            side_effect=[
                httpx.Response(200, json=rate_limited),
                httpx.Response(200, json=ok_body()),
            ]
        )
        async with LLMClient(make_settings()) as client:
            result = await client.complete("S", "U")

    assert result.content == "# answer"
    assert len(no_sleep) == 1


async def test_retries_exhausted_raises(no_sleep: list[float]) -> None:
    with respx.mock() as router:
        route = router.post(URL).mock(return_value=httpx.Response(429))
        async with LLMClient(make_settings(max_retries=2)) as client:
            with pytest.raises(LLMError, match="after 3 attempts"):
                await client.complete("S", "U")

    assert route.call_count == 3
    assert len(no_sleep) == 2


async def test_non_retryable_400_raises_with_status_and_body(no_sleep: list[float]) -> None:
    with respx.mock() as router:
        route = router.post(URL).mock(
            return_value=httpx.Response(400, text='{"error":"bad model"}')
        )
        async with LLMClient(make_settings()) as client:
            with pytest.raises(LLMError, match="HTTP 400") as info:
                await client.complete("S", "U")

    assert "bad model" in str(info.value)
    assert "sk-test-secret" not in str(info.value)
    assert route.call_count == 1
    assert no_sleep == []


async def test_non_retryable_error_object_raises(no_sleep: list[float]) -> None:
    with respx.mock() as router:
        router.post(URL).mock(
            return_value=httpx.Response(200, json={"error": {"code": 400, "message": "nope"}})
        )
        async with LLMClient(make_settings()) as client:
            with pytest.raises(LLMError, match="nope"):
                await client.complete("S", "U")

    assert no_sleep == []


async def test_error_body_is_truncated() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(401, text="x" * 5000))
        async with LLMClient(make_settings()) as client:
            with pytest.raises(LLMError) as info:
                await client.complete("S", "U")

    assert len(str(info.value)) < 700


async def test_list_content_parts_are_joined() -> None:
    content = [
        {"type": "text", "text": "# Over"},
        {"type": "reasoning", "text": "hidden"},
        {"type": "text", "text": "view"},
    ]
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body(content=content)))
        async with LLMClient(make_settings()) as client:
            result = await client.complete("S", "U")

    assert result.content == "# Overview"


async def test_usage_reasoning_and_cost_are_parsed() -> None:
    body = ok_body(
        model="anthropic/claude-sonnet-4.5",
        usage={
            "prompt_tokens": 1234,
            "completion_tokens": 567,
            "completion_tokens_details": {"reasoning_tokens": 89},
            "cost": 0.0042,
        },
    )
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=body))
        async with LLMClient(make_settings()) as client:
            result = await client.complete("S", "U")

    assert result.model == "anthropic/claude-sonnet-4.5"
    assert result.prompt_tokens == 1234
    assert result.completion_tokens == 567
    assert result.reasoning_tokens == 89
    assert result.cost_usd == pytest.approx(0.0042)


async def test_missing_usage_defaults_to_zero_and_no_cost() -> None:
    body = ok_body()
    del body["usage"]
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=body))
        async with LLMClient(make_settings()) as client:
            result = await client.complete("S", "U")

    assert result.prompt_tokens == 0
    assert result.completion_tokens == 0
    assert result.reasoning_tokens == 0
    assert result.cost_usd is None


async def test_length_finish_reason_logs_warning() -> None:
    body = ok_body("partial")
    body["choices"][0]["finish_reason"] = "length"
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=body))
        async with LLMClient(make_settings(max_output_tokens=321)) as client:
            with capture_logs() as logs:
                result = await client.complete("S", "U")

    assert result.content == "partial"
    truncated = [entry for entry in logs if entry["event"] == "llm_output_truncated"]
    assert len(truncated) == 1
    assert truncated[0]["log_level"] == "warning"
    assert truncated[0]["max_output_tokens"] == 321


async def test_empty_content_raises() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body(content="  ")))
        async with LLMClient(make_settings()) as client:
            with pytest.raises(LLMError, match="empty"):
                await client.complete("S", "U")


async def test_no_choices_raises() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json={"choices": []}))
        async with LLMClient(make_settings()) as client:
            with pytest.raises(LLMError, match="no choices"):
                await client.complete("S", "U")


async def test_non_json_success_raises() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, text="<html>oops</html>"))
        async with LLMClient(make_settings()) as client:
            with pytest.raises(LLMError, match="non-JSON"):
                await client.complete("S", "U")


async def test_missing_api_key_is_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY")
    async with LLMClient(make_settings()) as client:
        with pytest.raises(ConfigError):
            await client.complete("S", "U")


def test_fingerprint_is_stable_and_sensitive_to_settings() -> None:
    base = LLMClient(make_settings())
    same = LLMClient(make_settings())

    assert base.fingerprint() == same.fingerprint()
    assert base.fingerprint() != LLMClient(make_settings(model="other/model")).fingerprint()
    assert base.fingerprint() != LLMClient(make_settings(reasoning_effort="high")).fingerprint()
    assert base.fingerprint() != LLMClient(make_settings(max_output_tokens=1)).fingerprint()
    assert base.fingerprint() != LLMClient(make_settings(temperature=None)).fingerprint()
    assert base.fingerprint() != LLMClient(make_settings(reasoning_style="openai")).fingerprint()
    assert (
        base.fingerprint()
        != LLMClient(make_settings(extra_body={"provider": {"order": ["x"]}})).fingerprint()
    )


def test_fingerprint_ignores_extra_body_key_order() -> None:
    a = LLMClient(make_settings(extra_body={"a": 1, "b": 2}))
    b = LLMClient(make_settings(extra_body={"b": 2, "a": 1}))

    assert a.fingerprint() == b.fingerprint()
    assert len(a.fingerprint()) == 64


async def test_injected_http_client_is_not_closed() -> None:
    http = httpx.AsyncClient()
    client = LLMClient(make_settings(), client=http)
    await client.aclose()

    assert not http.is_closed
    await http.aclose()


@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh", "max", "none"])
async def test_openrouter_sends_every_effort_value(effort: str) -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(make_settings(reasoning_effort=effort)) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["reasoning"] == {"effort": effort, "exclude": True}


async def test_default_effort_omits_reasoning_object() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        async with LLMClient(make_settings(reasoning_effort="default")) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert "reasoning" not in body
    assert "reasoning_effort" not in body


async def test_exclude_false_is_not_sent() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        settings = make_settings(reasoning_effort="high", reasoning_exclude=False)
        async with LLMClient(settings) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["reasoning"] == {"effort": "high"}


async def test_max_tokens_takes_precedence_over_effort() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        settings = make_settings(
            reasoning_effort="high", reasoning_max_tokens=500, max_output_tokens=1000
        )
        async with LLMClient(settings) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["reasoning"] == {"max_tokens": 500, "exclude": True}


async def test_max_tokens_with_default_effort_sends_budget_only() -> None:
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
        settings = make_settings(
            reasoning_effort="default", reasoning_max_tokens=500, max_output_tokens=1000
        )
        async with LLMClient(settings) as client:
            await client.complete("S", "U")
        body = json.loads(router.calls.last.request.content)

    assert body["reasoning"] == {"max_tokens": 500, "exclude": True}


async def test_max_tokens_and_explicit_effort_log_warning() -> None:
    with capture_logs() as logs:
        LLMClient(
            make_settings(reasoning_effort="high", reasoning_max_tokens=500, max_output_tokens=1000)
        )

    assert [e for e in logs if e["event"] == "reasoning_effort_ignored"]


def test_openai_style_default_omits_reasoning_effort() -> None:
    body = llm_module.build_body(
        make_settings(reasoning_style="openai", reasoning_effort="default"), "S", "U"
    )

    assert "reasoning_effort" not in body
    assert "reasoning" not in body


def test_batch_body_has_no_stream_key() -> None:
    settings = make_settings()
    assert "stream" in llm_module.build_body(settings, "S", "U")
    assert "stream" not in llm_module.build_body(settings, "S", "U", for_batch=True)


def test_fingerprint_changes_for_reasoning_fields() -> None:
    base = LLMClient(make_settings()).fingerprint()

    assert base != LLMClient(make_settings(reasoning_effort="xhigh")).fingerprint()
    assert base != LLMClient(make_settings(reasoning_effort="default")).fingerprint()
    assert base != LLMClient(make_settings(reasoning_exclude=False)).fingerprint()
    assert (
        base
        != LLMClient(make_settings(reasoning_max_tokens=100, max_output_tokens=1000)).fingerprint()
    )


async def test_length_with_empty_content_raises_actionable_error() -> None:
    body = ok_body("")
    body["choices"][0]["finish_reason"] = "length"
    body["usage"] = {
        "prompt_tokens": 10,
        "completion_tokens": 300,
        "completion_tokens_details": {"reasoning_tokens": 299},
    }
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=body))
        async with LLMClient(make_settings(max_output_tokens=300)) as client:
            with pytest.raises(LLMError, match="reasoning_tokens=299") as info:
                await client.complete("S", "U")

    assert "llm.reasoning_effort" in str(info.value)


async def test_length_logs_completion_reasoning_and_visible_tokens() -> None:
    body = ok_body("partial")
    body["choices"][0]["finish_reason"] = "length"
    body["usage"] = {
        "prompt_tokens": 10,
        "completion_tokens": 302,
        "completion_tokens_details": {"reasoning_tokens": 301},
    }
    with respx.mock() as router:
        router.post(URL).mock(return_value=httpx.Response(200, json=body))
        async with LLMClient(make_settings(max_output_tokens=300)) as client:
            with capture_logs() as logs:
                await client.complete("S", "U")

    entry = next(e for e in logs if e["event"] == "llm_output_truncated")
    assert entry["completion_tokens"] == 302
    assert entry["reasoning_tokens"] == 301
    assert entry["visible_tokens"] == 1
