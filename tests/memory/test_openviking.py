import io
import json
import zipfile
from collections.abc import Iterator

import httpx
import pytest
import respx

from vyasa.config import OpenVikingSettings
from vyasa.errors import OpenVikingError
from vyasa.memory import openviking
from vyasa.memory.openviking import OpenVikingClient
from vyasa.models import Repo

BASE = "http://ov.test:1933"
PREFIX = "viking://resources/repos"
REPO_URI = f"{PREFIX}/team/sub-group/My-Repo-"
FILES = {"overview.md": "# Overview\n", "architecture.md": "# Architecture\n"}


def ok(result: object) -> httpx.Response:
    return httpx.Response(200, json={"status": "ok", "result": result})


def err(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(
        status, json={"status": "error", "error": {"code": code, "message": message}}
    )


def make_repo(path: str = "team/sub group/My Repo!") -> Repo:
    return Repo(
        project_id=1,
        path_with_namespace=path,
        name="My Repo!",
        default_branch="main",
        http_url_to_repo="https://git.example.com/x.git",
        web_url="https://git.example.com/x",
    )


@pytest.fixture(autouse=True)
def _no_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENVIKING_API_KEY", raising=False)


@pytest.fixture
def settings() -> OpenVikingSettings:
    return OpenVikingSettings(url=BASE, prefix=PREFIX, task_poll_interval=0, task_timeout=5)


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as mock:
        yield mock


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openviking, "_BACKOFF_BASE", 0.0)


def zip_entries(content: bytes) -> dict[str, str]:
    start = content.index(b"PK\x03\x04")
    with zipfile.ZipFile(io.BytesIO(content[start:])) as archive:
        return {name: archive.read(name).decode("utf-8") for name in archive.namelist()}


def test_repo_uri_sanitizes_segments(settings: OpenVikingSettings) -> None:
    client = OpenVikingClient(settings)
    assert client.repo_uri(make_repo()) == REPO_URI
    assert client.repo_uri(make_repo("team/../evil")) == f"{PREFIX}/team/-/evil"
    assert client.repo_uri(make_repo("a/b/c.d_e-f")) == f"{PREFIX}/a/b/c.d_e-f"
    assert client.repo_uri(make_repo("a/x//y")) == f"{PREFIX}/a/x/y"


def test_repo_uri_strips_trailing_slash_from_prefix() -> None:
    settings = OpenVikingSettings(url=BASE, prefix=f"{PREFIX}/")
    assert OpenVikingClient(settings).repo_uri(make_repo("g/r")) == f"{PREFIX}/g/r"


async def test_upload_repo_docs_flow(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    temp = router.post(f"{BASE}/api/v1/resources/temp_upload").mock(
        return_value=ok({"temp_file_id": "tmp-1"})
    )
    resources = router.post(f"{BASE}/api/v1/resources").mock(
        return_value=ok({"status": "accepted", "root_uri": REPO_URI, "task_id": "tsk-1"})
    )
    task = router.get(f"{BASE}/api/v1/tasks/tsk-1").mock(
        side_effect=[
            ok({"task_id": "tsk-1", "status": "pending"}),
            ok({"task_id": "tsk-1", "status": "completed", "result": {}}),
        ]
    )

    async with OpenVikingClient(settings) as client:
        root = await client.upload_repo_docs(
            make_repo(),
            FILES,
            tags=["gitlab=team/sub group/My Repo!"],
            reason="scheduled",
            instruction="keep it short",
        )

    assert root == REPO_URI
    assert task.call_count == 2

    upload_body = temp.calls.last.request.content
    assert b'name="file"' in upload_body
    assert b'name="upload_mode"' in upload_body
    assert zip_entries(upload_body) == FILES

    body = json.loads(resources.calls.last.request.content)
    assert body == {
        "temp_file_id": "tmp-1",
        "to": REPO_URI,
        "create_parent": True,
        "processing_mode": "semantic_and_vectors",
        "tags": ["gitlab=team/sub group/My Repo!"],
        "reason": "scheduled",
        "instruction": "keep it short",
        "preserve_structure": True,
        "source_name": "My Repo!",
        "wait": False,
    }


async def test_upload_omits_empty_reason_and_instruction_and_uses_vector_mode(
    router: respx.MockRouter,
) -> None:
    settings = OpenVikingSettings(url=BASE, prefix=PREFIX, processing_mode="vector")
    router.post(f"{BASE}/api/v1/resources/temp_upload").mock(
        return_value=ok({"temp_file_id": "tmp-2"})
    )
    resources = router.post(f"{BASE}/api/v1/resources").mock(
        return_value=ok({"root_uri": REPO_URI})
    )

    async with OpenVikingClient(settings) as client:
        await client.upload_repo_docs(make_repo(), FILES, tags=[])

    body = json.loads(resources.calls.last.request.content)
    assert "reason" not in body
    assert "instruction" not in body
    assert body["processing_mode"] == "vectors_only"


@pytest.mark.parametrize("state", ["failed", "cancelled"])
async def test_failed_task_raises(
    router: respx.MockRouter, settings: OpenVikingSettings, state: str
) -> None:
    router.get(f"{BASE}/api/v1/tasks/tsk-9").mock(
        return_value=ok({"task_id": "tsk-9", "status": state, "error": "boom"})
    )
    async with OpenVikingClient(settings) as client:
        with pytest.raises(OpenVikingError, match=f"{state}.*boom"):
            await client.wait_task("tsk-9")


async def test_wait_task_times_out(router: respx.MockRouter) -> None:
    settings = OpenVikingSettings(url=BASE, task_poll_interval=0, task_timeout=0)
    router.get(f"{BASE}/api/v1/tasks/tsk-3").mock(
        return_value=ok({"task_id": "tsk-3", "status": "running"})
    )
    async with OpenVikingClient(settings) as client:
        with pytest.raises(OpenVikingError, match="not completed"):
            await client.wait_task("tsk-3")


async def test_409_is_retried_then_succeeds(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    route = router.get(f"{BASE}/api/v1/fs/ls").mock(
        side_effect=[err(409, "CONFLICT", "busy"), ok(["viking://a/x.md"])]
    )
    async with OpenVikingClient(settings) as client:
        assert await client.list_children("viking://a") == ["viking://a/x.md"]
    assert route.call_count == 2


async def test_persistent_503_gives_up_after_five_attempts(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    route = router.get(f"{BASE}/api/v1/content/read").mock(
        return_value=err(503, "UNAVAILABLE", "down")
    )
    async with OpenVikingClient(settings) as client:
        with pytest.raises(OpenVikingError, match="UNAVAILABLE.*down"):
            await client.read("viking://a/x.md")
    assert route.call_count == 5


async def test_connect_error_is_retried(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    route = router.get(f"{BASE}/api/v1/fs/ls").mock(
        side_effect=[httpx.ConnectError("refused"), ok([])]
    )
    async with OpenVikingClient(settings) as client:
        assert await client.list_children("viking://a") == []
    assert route.call_count == 2


async def test_non_retryable_error_raises_immediately(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    router.post(f"{BASE}/api/v1/resources/temp_upload").mock(
        return_value=ok({"temp_file_id": "tmp-4"})
    )
    route = router.post(f"{BASE}/api/v1/resources").mock(
        return_value=err(400, "INVALID_ARGUMENT", "bad to")
    )
    async with OpenVikingClient(settings) as client:
        with pytest.raises(OpenVikingError, match="INVALID_ARGUMENT.*bad to"):
            await client.upload_repo_docs(make_repo(), FILES, tags=[])
    assert route.call_count == 1


async def test_delete_uri_sends_recursive_wait_and_ignores_404(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    route = router.delete(f"{BASE}/api/v1/resources").mock(
        side_effect=[err(404, "NOT_FOUND", "gone"), ok({"uri": REPO_URI})]
    )
    async with OpenVikingClient(settings) as client:
        await client.delete_uri(REPO_URI)
        await client.delete_uri(REPO_URI)

    params = route.calls[0].request.url.params
    assert params["uri"] == REPO_URI
    assert params["recursive"] == "true"
    assert params["wait"] == "true"
    assert route.call_count == 2


async def test_delete_uri_raises_on_server_error(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    router.delete(f"{BASE}/api/v1/resources").mock(return_value=err(500, "INTERNAL", "disk full"))
    async with OpenVikingClient(settings) as client:
        with pytest.raises(OpenVikingError, match="disk full"):
            await client.delete_uri(REPO_URI)


async def test_read_returns_content_or_none(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    router.get(f"{BASE}/api/v1/content/read", params={"uri": "viking://a/x.md"}).mock(
        return_value=ok("# hi")
    )
    router.get(f"{BASE}/api/v1/content/read", params={"uri": "viking://a/none.md"}).mock(
        return_value=err(404, "NOT_FOUND", "nope")
    )
    async with OpenVikingClient(settings) as client:
        assert await client.read("viking://a/x.md") == "# hi"
        assert await client.read("viking://a/none.md") is None


async def test_list_children_accepts_entries_and_strings(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    router.get(f"{BASE}/api/v1/fs/ls", params={"uri": REPO_URI}).mock(
        return_value=ok([{"uri": f"{REPO_URI}/overview.md"}, f"{REPO_URI}/operations.md", {}])
    )
    router.get(f"{BASE}/api/v1/fs/ls", params={"uri": "viking://missing"}).mock(
        return_value=err(404, "NOT_FOUND", "nope")
    )
    async with OpenVikingClient(settings) as client:
        assert await client.list_children(REPO_URI) == [
            f"{REPO_URI}/overview.md",
            f"{REPO_URI}/operations.md",
        ]
        assert await client.list_children("viking://missing") == []


async def test_health(router: respx.MockRouter, settings: OpenVikingSettings) -> None:
    router.get(f"{BASE}/health").mock(return_value=httpx.Response(200, json={"status": "ok"}))
    async with OpenVikingClient(settings) as client:
        assert await client.health() is True


async def test_health_false_when_unreachable(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    router.get(f"{BASE}/health").mock(side_effect=httpx.ConnectError("refused"))
    async with OpenVikingClient(settings) as client:
        assert await client.health() is False


async def test_auth_and_account_headers_present(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENVIKING_API_KEY", "secret-key")
    settings = OpenVikingSettings(url=BASE, account="acme", user="bot")
    route = router.get(f"{BASE}/api/v1/fs/ls").mock(return_value=ok([]))

    async with OpenVikingClient(settings) as client:
        await client.list_children("viking://a")

    headers = route.calls.last.request.headers
    assert headers["Authorization"] == "Bearer secret-key"
    assert headers["X-OpenViking-Account"] == "acme"
    assert headers["X-OpenViking-User"] == "bot"


async def test_auth_and_account_headers_absent(
    router: respx.MockRouter, settings: OpenVikingSettings
) -> None:
    route = router.get(f"{BASE}/api/v1/fs/ls").mock(return_value=ok([]))

    async with OpenVikingClient(settings) as client:
        await client.list_children("viking://a")

    headers = route.calls.last.request.headers
    assert "Authorization" not in headers
    assert "X-OpenViking-Account" not in headers
    assert "X-OpenViking-User" not in headers


async def test_api_key_never_appears_in_errors(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENVIKING_API_KEY", "secret-key")
    settings = OpenVikingSettings(url=BASE)
    router.get(f"{BASE}/api/v1/fs/ls").mock(return_value=err(401, "UNAUTHENTICATED", "bad key"))

    async with OpenVikingClient(settings) as client:
        with pytest.raises(OpenVikingError) as excinfo:
            await client.list_children("viking://a")
    assert "secret-key" not in str(excinfo.value)


async def test_invalid_section_name_rejected(settings: OpenVikingSettings) -> None:
    async with OpenVikingClient(settings) as client:
        with pytest.raises(ValueError):
            await client.upload_repo_docs(make_repo(), {"../x.md": "x"}, tags=[])


async def test_upload_requires_files(settings: OpenVikingSettings) -> None:
    async with OpenVikingClient(settings) as client:
        with pytest.raises(ValueError):
            await client.upload_repo_docs(make_repo(), {}, tags=[])
