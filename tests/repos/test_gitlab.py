import re
from typing import Any

import httpx
import pytest
import respx

from vyasa.config import GitLabSettings
from vyasa.errors import GitLabError
from vyasa.models import Repo
from vyasa.repos import gitlab
from vyasa.repos.gitlab import GitLabClient
from vyasa.repos.ignore import IgnoreMatcher

BASE = "https://gl.example.com/api/v4"
TOKEN = "tok-secret-value"


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gitlab, "RETRY_BASE_DELAY", 0.0)


@pytest.fixture(autouse=True)
def _token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITLAB_TOKEN", TOKEN)


@pytest.fixture
def api():
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        yield router


def make_settings(**overrides: Any) -> GitLabSettings:
    values: dict[str, Any] = {"url": "https://gl.example.com", "groups": ["grp"]}
    values.update(overrides)
    return GitLabSettings(**values)


def project(pid: int, path: str, **extra: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": pid,
        "path_with_namespace": path,
        "name": path.rsplit("/", 1)[-1],
        "default_branch": "main",
        "http_url_to_repo": f"https://gl.example.com/{path}.git",
        "web_url": f"https://gl.example.com/{path}",
        "description": None,
        "topics": ["py"],
        "archived": False,
        "empty_repo": False,
        "last_activity_at": "2026-01-01T00:00:00Z",
    }
    data.update(extra)
    return data


def repo(pid: int = 1, default_branch: str | None = "main") -> Repo:
    return Repo(
        project_id=pid,
        path_with_namespace="grp/app",
        name="app",
        default_branch=default_branch,
        http_url_to_repo="https://gl.example.com/grp/app.git",
        web_url="https://gl.example.com/grp/app",
    )


async def test_discover_paginates_dedupes_and_filters(api: respx.MockRouter) -> None:
    page1 = [
        project(1, "grp/app"),
        project(2, "grp/old", archived=True),
        project(3, "grp/fork", forked_from_project={"id": 99}),
    ]
    page2 = [
        project(4, "grp/empty", empty_repo=True),
        project(5, "grp/shared"),
        project(6, "grp/excluded-one"),
    ]

    def groups(request: httpx.Request) -> httpx.Response:
        if "id_after" in request.url.params:
            return httpx.Response(200, json=page2)
        link = f'<{BASE}/groups/grp/projects?pagination=keyset&id_after=3>; rel="next"'
        return httpx.Response(200, json=page1, headers={"Link": link})

    api.get(url__regex=rf"^{re.escape(BASE)}/groups/grp/projects").mock(side_effect=groups)
    api.get(url__regex=rf"^{re.escape(BASE)}/groups/broken/projects").mock(
        return_value=httpx.Response(404)
    )
    api.get(f"{BASE}/projects/grp%2Fshared").mock(return_value=httpx.Response(200, json=page2[1]))
    api.get(f"{BASE}/projects/other%2Fmissing").mock(return_value=httpx.Response(404))

    settings = make_settings(
        groups=["grp", "broken"],
        repos=["grp/shared", "other/missing"],
        exclude_repos=["grp/excluded*"],
    )
    async with GitLabClient(settings) as client:
        repos = await client.discover()

    assert [r.project_id for r in repos] == [1, 5]
    assert repos[0].forked is False
    assert all(TOKEN not in str(r) for r in repos)


async def test_discover_raises_when_all_sources_fail(api: respx.MockRouter) -> None:
    api.get(url__regex=rf"^{re.escape(BASE)}/groups/").mock(return_value=httpx.Response(404))
    settings = make_settings(groups=["nope"])
    async with GitLabClient(settings) as client:
        with pytest.raises(GitLabError):
            await client.discover()


async def test_discover_marks_incomplete_when_a_source_fails(api: respx.MockRouter) -> None:
    api.get(f"{BASE}/projects/grp%2Fgood").mock(
        return_value=httpx.Response(200, json=project(1, "grp/good"))
    )
    api.get(f"{BASE}/projects/grp%2Fbad").mock(return_value=httpx.Response(404))
    settings = make_settings(groups=[], repos=["grp/good", "grp/bad"])
    async with GitLabClient(settings) as client:
        repos = await client.discover()
    assert [r.project_id for r in repos] == [1]
    assert client.last_discovery_complete is False


async def test_discover_marks_complete_when_all_sources_succeed(api: respx.MockRouter) -> None:
    api.get(f"{BASE}/projects/grp%2Fgood").mock(
        return_value=httpx.Response(200, json=project(1, "grp/good"))
    )
    settings = make_settings(groups=[], repos=["grp/good"])
    async with GitLabClient(settings) as client:
        await client.discover()
    assert client.last_discovery_complete is True


async def test_current_user_returns_username(api: respx.MockRouter) -> None:
    api.get(f"{BASE}/user").mock(return_value=httpx.Response(200, json={"username": "bot"}))
    async with GitLabClient(make_settings()) as client:
        assert await client.current_user() == "bot"


async def test_list_group_projects_falls_back_to_x_next_page(api: respx.MockRouter) -> None:
    def groups(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=[project(2, "grp/b")])
        return httpx.Response(200, json=[project(1, "grp/a")], headers={"x-next-page": "2"})

    api.get(url__regex=rf"^{re.escape(BASE)}/groups/grp/projects").mock(side_effect=groups)
    async with GitLabClient(make_settings()) as client:
        repos = await client.list_group_projects("grp")
    assert [r.project_id for r in repos] == [1, 2]


async def test_get_head_commit_404_returns_none(api: respx.MockRouter) -> None:
    api.get(url__regex=rf"^{re.escape(BASE)}/projects/1/repository/branches/").mock(
        return_value=httpx.Response(404)
    )
    async with GitLabClient(make_settings()) as client:
        assert await client.get_head_commit(repo()) is None


async def test_get_head_commit_without_default_branch_skips_request(
    api: respx.MockRouter,
) -> None:
    async with GitLabClient(make_settings()) as client:
        assert await client.get_head_commit(repo(default_branch=None)) is None
    assert api.calls.call_count == 0


async def test_get_head_commit_returns_commit_fields(api: respx.MockRouter) -> None:
    commit = {
        "id": "a" * 40,
        "short_id": "aaaaaaaa",
        "title": "t",
        "message": "t\n",
        "author_name": "me",
        "committed_date": "2026-01-01T00:00:00Z",
        "extra": "ignored",
    }
    api.get(f"{BASE}/projects/1/repository/branches/main").mock(
        return_value=httpx.Response(200, json={"name": "main", "commit": commit})
    )
    async with GitLabClient(make_settings()) as client:
        result = await client.get_head_commit(repo())
    assert result is not None
    assert result["id"] == "a" * 40
    assert "extra" not in result


async def test_get_languages_error_returns_empty(api: respx.MockRouter) -> None:
    api.get(f"{BASE}/projects/1/languages").mock(return_value=httpx.Response(500))
    async with GitLabClient(make_settings()) as client:
        assert await client.get_languages(repo()) == {}


async def test_compare_builds_changeset(api: respx.MockRouter) -> None:
    diffs = [
        {"old_path": "src/a.py", "new_path": "src/a.py", "diff": "@@ -1 +1 @@\n-a\n+b\n"},
        {"old_path": "node_modules/x/i.js", "new_path": "node_modules/x/i.js", "diff": "+x\n"},
        {"old_path": "yarn.lock", "new_path": "yarn.lock", "diff": "+lock\n"},
        {"old_path": "src/new.py", "new_path": "src/new.py", "new_file": True, "diff": "+n\n"},
        {
            "old_path": "src/gone.py",
            "new_path": "src/gone.py",
            "deleted_file": True,
            "diff": "-g\n",
        },
        {"old_path": "src/old.py", "new_path": "src/moved.py", "renamed_file": True, "diff": ""},
    ]
    route = api.get(f"{BASE}/projects/1/repository/compare").mock(
        return_value=httpx.Response(200, json={"commit": {}, "diffs": diffs})
    )
    ignore = IgnoreMatcher(["node_modules", "*.lock"])
    async with GitLabClient(make_settings()) as client:
        change = await client.compare(repo(), "old" * 13 + "o", "new" * 13 + "n", ignore=ignore)

    params = route.calls.last.request.url.params
    assert params["straight"] == "true"
    assert change.changed_files == ["src/a.py", "src/new.py", "src/gone.py", "src/moved.py"]
    assert change.added == ["src/new.py"]
    assert change.deleted == ["src/gone.py"]
    assert change.renamed == [("src/old.py", "src/moved.py")]
    assert "node_modules" not in change.diff_text
    assert "yarn.lock" not in change.diff_text
    assert "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-a\n+b\n\n" in change.diff_text
    assert change.diff_tokens == len(change.diff_text) // 4
    assert change.truncated is False


async def test_compare_flags_truncation(api: respx.MockRouter) -> None:
    diffs = [
        {"old_path": "a.py", "new_path": "a.py", "too_large": True, "diff": ""},
        {"old_path": "b.py", "new_path": "b.py", "diff": ""},
    ]
    api.get(f"{BASE}/projects/1/repository/compare").mock(
        return_value=httpx.Response(200, json={"diffs": diffs})
    )
    async with GitLabClient(make_settings()) as client:
        change = await client.compare(repo(), "a" * 40, "b" * 40)
    assert change.truncated is True


async def test_compare_cuts_diff_text_at_max_chars(api: respx.MockRouter) -> None:
    diffs = [{"old_path": "a.py", "new_path": "a.py", "diff": "+" + "x" * 500 + "\n"}]
    api.get(f"{BASE}/projects/1/repository/compare").mock(
        return_value=httpx.Response(200, json={"diffs": diffs, "compare_timeout": False})
    )
    async with GitLabClient(make_settings()) as client:
        change = await client.compare(repo(), "a" * 40, "b" * 40, max_diff_chars=100)
    assert len(change.diff_text) == 100
    assert change.truncated is True


async def test_compare_unknown_sha_raises(api: respx.MockRouter) -> None:
    api.get(f"{BASE}/projects/1/repository/compare").mock(return_value=httpx.Response(404))
    async with GitLabClient(make_settings()) as client:
        with pytest.raises(GitLabError):
            await client.compare(repo(), "a" * 40, "b" * 40)


async def test_retries_429_then_succeeds(api: respx.MockRouter) -> None:
    route = api.get(f"{BASE}/projects/1/repository/branches/main").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, json={"commit": {"id": "c"}}),
        ]
    )
    async with GitLabClient(make_settings()) as client:
        result = await client.get_head_commit(repo())
    assert result is not None and result["id"] == "c"
    assert route.call_count == 2


async def test_retries_connect_error_then_succeeds(api: respx.MockRouter) -> None:
    route = api.get(f"{BASE}/projects/1/repository/branches/main").mock(
        side_effect=[
            httpx.ConnectError("boom"),
            httpx.Response(200, json={"commit": {"id": "d"}}),
        ]
    )
    async with GitLabClient(make_settings()) as client:
        result = await client.get_head_commit(repo())
    assert result is not None and result["id"] == "d"
    assert route.call_count == 2


async def test_final_failure_raises_without_token(api: respx.MockRouter) -> None:
    route = api.get(f"{BASE}/projects/1/repository/branches/main").mock(
        return_value=httpx.Response(503)
    )
    async with GitLabClient(make_settings()) as client:
        with pytest.raises(GitLabError, match="503") as info:
            await client.get_head_commit(repo())
    assert route.call_count == gitlab.MAX_RETRIES + 1
    assert TOKEN not in str(info.value)
