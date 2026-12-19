import json
from typing import Any

import httpx
import pytest
import respx

from vyasa.config import LLMSettings
from vyasa.errors import LLMError
from vyasa.llm import batch as batch_module
from vyasa.llm.batch import BatchTooLargeError, OpenRouterBatchClient

BASE = "https://llm.test/v1"
BATCHES = f"{BASE}/batches"


def make_settings(**overrides: Any) -> LLMSettings:
    values: dict[str, Any] = {
        "base_url": BASE,
        "api_key_env": "LLM_API_KEY",
        "model": "anthropic/claude-haiku-5.5",
        "max_retries": 2,
        "mode": "batch",
        "batch": {"provider_only": ["Anthropic"]},
    }
    values.update(overrides)
    return LLMSettings(**values)


def completion(content: str = "# answer") -> dict[str, Any]:
    return {
        "model": "anthropic/claude-haiku-5.5",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0001},
    }


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret")


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(batch_module.asyncio, "sleep", fake_sleep)
    return delays


async def test_submit_orders_envelope_keys_and_requests_last() -> None:
    with respx.mock() as router:
        route = router.post(BATCHES).mock(
            return_value=httpx.Response(202, json={"id": "batch-1", "status": "validating"})
        )
        async with OpenRouterBatchClient(make_settings()) as client:
            batch_id = await client.submit([("c1", {"model": "m", "messages": []})])

    body = json.loads(route.calls.last.request.content)
    assert batch_id == "batch-1"
    assert list(body) == ["endpoint", "model", "provider", "completion_window", "requests"]
    assert body["endpoint"] == "/v1/chat/completions"
    assert body["provider"] == {"only": ["Anthropic"]}
    assert body["requests"] == [{"custom_id": "c1", "body": {"model": "m", "messages": []}}]


async def test_submit_omits_provider_when_not_configured() -> None:
    with respx.mock() as router:
        route = router.post(BATCHES).mock(
            return_value=httpx.Response(202, json={"id": "b", "status": "validating"})
        )
        async with OpenRouterBatchClient(make_settings(batch={})) as client:
            await client.submit([("c1", {})])

    assert "provider" not in json.loads(route.calls.last.request.content)


async def test_submit_402_raises_clear_error() -> None:
    with respx.mock() as router:
        router.post(BATCHES).mock(return_value=httpx.Response(402, text="no credit"))
        async with OpenRouterBatchClient(make_settings()) as client:
            with pytest.raises(LLMError, match="needs more credit"):
                await client.submit([("c1", {})])


async def test_submit_413_raises_too_large() -> None:
    with respx.mock() as router:
        router.post(BATCHES).mock(return_value=httpx.Response(413, text="too many"))
        async with OpenRouterBatchClient(make_settings()) as client:
            with pytest.raises(BatchTooLargeError):
                await client.submit([("c1", {})])


async def test_submit_error_object_in_accepted_response_raises() -> None:
    with respx.mock() as router:
        router.post(BATCHES).mock(
            return_value=httpx.Response(
                202, json={"id": "b", "status": "failed", "error": {"message": "bad model"}}
            )
        )
        async with OpenRouterBatchClient(make_settings()) as client:
            with pytest.raises(LLMError, match="bad model"):
                await client.submit([("c1", {})])


async def test_get_reads_status_and_cost() -> None:
    payload = {
        "id": "b",
        "status": "completed",
        "usage": {"prompt_tokens": 40, "completion_tokens": 12, "cost": 0.5},
        "error": None,
    }
    with respx.mock() as router:
        router.get(f"{BATCHES}/b").mock(return_value=httpx.Response(200, json=payload))
        async with OpenRouterBatchClient(make_settings()) as client:
            status = await client.get("b")

    assert status.status == "completed"
    assert status.cost_usd == 0.5
    assert status.prompt_tokens == 40
    assert status.completion_tokens == 12


async def test_iter_results_paginates_retries_409_and_parses_rows(no_sleep: list[float]) -> None:
    first = {
        "data": [{"custom_id": "c1", "response": {"status_code": 200, "body": completion("one")}}],
        "has_more": True,
        "next_cursor": "cur-2",
    }
    second = {
        "data": [
            {
                "custom_id": "c2",
                "response": None,
                "error": {"message": "max_tokens too large"},
            }
        ],
        "has_more": False,
        "next_cursor": None,
    }
    with respx.mock() as router:
        route = router.get(f"{BATCHES}/b/results").mock(
            side_effect=[
                httpx.Response(409, text="running"),
                httpx.Response(200, json=first),
                httpx.Response(200, json=second),
            ]
        )
        async with OpenRouterBatchClient(make_settings()) as client:
            rows = [row async for row in client.iter_results("b")]

    assert len(no_sleep) == 1
    assert route.calls[2].request.url.params["cursor"] == "cur-2"
    assert rows[0].custom_id == "c1"
    assert rows[0].result is not None
    assert rows[0].result.content == "one"
    assert rows[1].custom_id == "c2"
    assert rows[1].result is None
    assert rows[1].error == "max_tokens too large"


async def test_cancel_unsupported_returns_false_and_success_returns_true() -> None:
    with respx.mock() as router:
        router.post(f"{BATCHES}/b/cancel").mock(
            side_effect=[httpx.Response(403, text="disabled"), httpx.Response(200, json={})]
        )
        async with OpenRouterBatchClient(make_settings()) as client:
            assert await client.cancel("b") is False
            assert await client.cancel("b") is True
