import asyncio
import json
import os
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from vyasa.config import (
    GitLabSettings,
    IncrementalSettings,
    LLMSettings,
    OpenVikingSettings,
    Settings,
    StateSettings,
)
from vyasa.llm import LLMClient
from vyasa.llm.skill import Skill, load_skill
from vyasa.memory.openviking import OpenVikingClient
from vyasa.models import Repo
from vyasa.pipeline import Outcome, Pipeline, _tag_value
from vyasa.processor.sections import SECTIONS
from vyasa.repos import gitlab
from vyasa.repos.gitlab import GitLabClient
from vyasa.repos.ignore import IgnoreMatcher
from vyasa.state import StateStore

GL = "https://gl.example.com/api/v4"
LLM_URL = "https://llm.test/v1/chat/completions"
OV = "http://ov.test"
PID = 7
PATH = "grp/app"
GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **GIT_ENV},
    )
    return result.stdout.strip()


def commit_files(repo_dir: Path, files: dict[str, str]) -> str:
    for name, text in files.items():
        target = repo_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    git(repo_dir, "add", "-A")
    git(repo_dir, "commit", "-q", "-m", "change")
    return git(repo_dir, "rev-parse", "HEAD")


def sections_reply(tag: str = "v1") -> str:
    return "\n\n".join(f"## {s.title}\n\nBody {tag} for {s.key}." for s in SECTIONS)


def llm_body(content: str) -> dict[str, Any]:
    return {
        "model": "test/model",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def diff_entry(path: str) -> dict[str, Any]:
    return {
        "old_path": path,
        "new_path": path,
        "diff": "@@ -1 +1 @@\n-a\n+b\n",
        "new_file": False,
        "deleted_file": False,
        "renamed_file": False,
    }


def exact(url: str) -> re.Pattern[str]:
    return re.compile(re.escape(url) + r"(\?.*)?$")


@dataclass
class Env:
    settings: Settings
    origin: Path
    repo: Repo
    gitlab: GitLabClient
    llm: LLMClient
    ov: OpenVikingClient
    store: StateStore
    skill: Skill
    ignore: IgnoreMatcher
    head: str = ""
    branch_status: int = 200
    compare_status: int = 200
    compare_diffs: list[dict[str, Any]] = field(default_factory=list)
    llm_status: int = 200
    llm_reply: str = sections_reply()
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    uploads: list[bytes] = field(default_factory=list)
    imports: list[dict[str, Any]] = field(default_factory=list)

    def pipeline(self, skill: Skill | None = None) -> Pipeline:
        return Pipeline(
            self.settings,
            self.gitlab,
            self.llm,
            self.ov,
            self.store,
            skill or self.skill,
            self.ignore,
        )

    def commit(self, files: dict[str, str]) -> str:
        self.head = commit_files(self.origin, files)
        return self.head


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    monkeypatch.setenv("GITLAB_TOKEN", "gl-token")
    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    monkeypatch.delenv("OPENVIKING_API_KEY", raising=False)
    monkeypatch.setattr(gitlab, "RETRY_BASE_DELAY", 0.0)

    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")

    settings = Settings(
        gitlab=GitLabSettings(url="https://gl.example.com", groups=[], repos=[PATH]),
        llm=LLMSettings(base_url="https://llm.test/v1", model="test/model", max_retries=0),
        openviking=OpenVikingSettings(url=OV),
        incremental=IncrementalSettings(max_changed_files_ratio=1.0),
        state=StateSettings(data_dir=str(tmp_path / "data")),
    )
    repo = Repo(
        project_id=PID,
        path_with_namespace=PATH,
        name="app",
        default_branch="main",
        http_url_to_repo=origin.as_uri(),
        web_url="https://gl.example.com/grp/app",
    )
    instance = Env(
        settings=settings,
        origin=origin,
        repo=repo,
        gitlab=GitLabClient(settings.gitlab),
        llm=LLMClient(settings.llm),
        ov=OpenVikingClient(settings.openviking),
        store=StateStore(settings.state.db_path),
        skill=load_skill(None),
        ignore=IgnoreMatcher(settings.ignore.all_patterns()),
    )
    instance.commit(
        {
            "README.md": "# app\n",
            "src/main.py": "def main():\n    return 1\n",
            "package-lock.json": "{}\n",
        }
    )

    def branch(request: httpx.Request) -> httpx.Response:
        if instance.branch_status != 200:
            return httpx.Response(instance.branch_status, json={"message": "404"})
        commit = {
            "id": instance.head,
            "short_id": instance.head[:8],
            "title": "change",
            "message": "change",
            "author_name": "t",
            "committed_date": "2026-01-01T00:00:00Z",
        }
        return httpx.Response(200, json={"commit": commit})

    def compare(request: httpx.Request) -> httpx.Response:
        if instance.compare_status != 200:
            return httpx.Response(instance.compare_status, json={"message": "unknown"})
        return httpx.Response(200, json={"diffs": instance.compare_diffs, "compare_timeout": False})

    def llm(request: httpx.Request) -> httpx.Response:
        instance.llm_calls.append(json.loads(request.content))
        if instance.llm_status != 200:
            return httpx.Response(instance.llm_status, json={"error": {"message": "boom"}})
        return httpx.Response(200, json=llm_body(instance.llm_reply))

    def temp_upload(request: httpx.Request) -> httpx.Response:
        instance.uploads.append(request.content)
        return httpx.Response(200, json={"status": "ok", "result": {"temp_file_id": "tmp-1"}})

    def resources(request: httpx.Request) -> httpx.Response:
        instance.imports.append(json.loads(request.content))
        root = instance.ov.repo_uri(instance.repo)
        return httpx.Response(200, json={"status": "ok", "result": {"root_uri": root}})

    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        router.get(exact(f"{GL}/projects/{PID}/repository/branches/main")).mock(side_effect=branch)
        router.get(exact(f"{GL}/projects/{PID}/languages")).mock(
            return_value=httpx.Response(200, json={"C++": 60.0, "Python": 40.0})
        )
        router.get(exact(f"{GL}/projects/{PID}/repository/compare")).mock(side_effect=compare)
        router.post(exact(LLM_URL)).mock(side_effect=llm)
        router.post(exact(f"{OV}/api/v1/resources/temp_upload")).mock(side_effect=temp_upload)
        router.post(exact(f"{OV}/api/v1/resources")).mock(side_effect=resources)
        yield instance


async def test_first_run_ingests_full_and_publishes_all_sections(env: Env) -> None:
    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.FULL
    assert result.sha == env.head
    assert result.error is None
    state = env.store.get(PID)
    assert state is not None
    assert state.last_status == "ok"
    assert state.last_sha == env.head
    assert state.ov_uri == env.ov.repo_uri(env.repo)
    assert set(state.sections) == {s.key for s in SECTIONS}
    assert state.last_full_at is not None
    assert len(env.llm_calls) == 1

    assert len(env.uploads) == 1
    for section in SECTIONS:
        assert f"{section.key}.md".encode() in env.uploads[0]

    tags = env.imports[0]["tags"]
    assert "repo=grp/app" in tags
    assert "lang=C-" in tags
    assert all(re.fullmatch(r"[A-Za-z0-9._/=-]+", tag) for tag in tags)


async def test_unchanged_head_is_skipped(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.SKIPPED
    assert len(env.llm_calls) == 1


async def test_new_commit_runs_incremental_and_merges_sections(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)
    env.commit({"src/new.py": "x = 2\n"})
    env.compare_diffs = [diff_entry("src/new.py")]
    env.llm_reply = f"## {SECTIONS[0].title}\n\nUpdated overview."

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.INCREMENTAL
    state = env.store.get(PID)
    assert state is not None
    assert state.last_sha == env.head
    assert state.incremental_count == 1
    assert state.sections[SECTIONS[0].key] == "Updated overview."
    assert state.sections[SECTIONS[1].key] == f"Body v1 for {SECTIONS[1].key}."


async def test_only_ignored_files_changed_yields_no_changes(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)
    env.commit({"package-lock.json": '{"changed": true}\n'})
    env.compare_diffs = [diff_entry("package-lock.json")]

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.NO_CHANGES
    state = env.store.get(PID)
    assert state is not None
    assert state.last_sha == env.head
    assert state.last_status == "no_changes"
    assert state.incremental_count == 0
    assert len(env.llm_calls) == 1


async def test_llm_no_changes_marker_bumps_incremental_count(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)
    env.commit({"src/new.py": "x = 2\n"})
    env.compare_diffs = [diff_entry("src/new.py")]
    env.llm_reply = "NO_CHANGES"

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.NO_CHANGES
    state = env.store.get(PID)
    assert state is not None
    assert state.last_sha == env.head
    assert state.incremental_count == 1
    assert state.sections[SECTIONS[0].key] == f"Body v1 for {SECTIONS[0].key}."


async def test_compare_failure_forces_full_refresh(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)
    env.commit({"src/new.py": "x = 2\n"})
    env.compare_status = 404

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.FULL
    assert len(env.llm_calls) == 2


async def test_llm_error_keeps_previous_sha_and_sections(env: Env) -> None:
    first = await env.pipeline().process_repo(env.repo)
    before = env.store.get(PID)
    env.commit({"src/new.py": "x = 2\n"})
    env.compare_diffs = [diff_entry("src/new.py")]
    env.llm_status = 400

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.ERROR
    assert result.error
    state = env.store.get(PID)
    assert state is not None
    assert state.last_status == "error"
    assert state.last_error
    assert state.last_sha == first.sha
    assert state.sections == before.sections


async def test_failed_run_recovers_on_next_cycle(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)
    env.commit({"src/new.py": "x = 2\n"})
    env.compare_diffs = [diff_entry("src/new.py")]
    env.llm_status = 400
    await env.pipeline().process_repo(env.repo)

    env.llm_status = 200
    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.INCREMENTAL
    state = env.store.get(PID)
    assert state is not None
    assert state.last_status == "ok"
    assert state.last_error is None


async def test_skill_change_forces_full_refresh(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)
    changed = replace(env.skill, hash="changed-skill-hash")

    result = await env.pipeline(skill=changed).process_repo(env.repo)

    assert result.outcome is Outcome.FULL
    state = env.store.get(PID)
    assert state is not None
    assert state.skill_hash == "changed-skill-hash"


async def test_missing_default_branch_is_skipped(env: Env) -> None:
    env.branch_status = 404

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.SKIPPED
    assert env.store.get(PID) is None
    assert env.llm_calls == []


async def test_cancellation_propagates(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    async def cancelled(system: str, user: str) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(env.llm, "complete", cancelled)

    with pytest.raises(asyncio.CancelledError):
        await env.pipeline().process_repo(env.repo)


def test_tag_values_are_sanitized() -> None:
    assert _tag_value("C++") == "C-"
    assert _tag_value("grp/app") == "grp/app"
    assert len(_tag_value("x" * 500)) == 200


async def test_custom_skill_path_loads(env: Env, tmp_path: Path) -> None:
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: custom\n---\nCustom instructions.\n")
    skill = load_skill(skill_dir)
    assert skill.name == "custom"
    assert skill.full_prompt.startswith("Custom instructions.")
    assert skill.hash != load_skill(None).hash


async def test_refresh_request_forces_full_on_unchanged_head(env: Env) -> None:
    await env.pipeline().process_repo(env.repo)
    env.store.request_refresh([PID])

    result = await env.pipeline().process_repo(env.repo)

    assert result.outcome is Outcome.FULL
    assert len(env.llm_calls) == 2
    state = env.store.get(PID)
    assert state is not None
    assert state.refresh_requested is False
    assert (await env.pipeline().process_repo(env.repo)).outcome is Outcome.SKIPPED
