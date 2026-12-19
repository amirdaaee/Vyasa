import json
import os
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from vyasa import scheduler
from vyasa.config import (
    BatchSettings,
    GitLabSettings,
    IncrementalSettings,
    LLMSettings,
    OpenVikingSettings,
    Settings,
    StateSettings,
)
from vyasa.llm import LLMClient
from vyasa.llm.batch import OpenRouterBatchClient
from vyasa.llm.skill import load_skill
from vyasa.memory.openviking import OpenVikingClient
from vyasa.models import Repo
from vyasa.pipeline import Pipeline
from vyasa.processor.sections import SECTIONS
from vyasa.repos import gitlab
from vyasa.repos.gitlab import GitLabClient
from vyasa.repos.ignore import IgnoreMatcher
from vyasa.state import StateStore

GL = "https://gl.example.com/api/v4"
BATCHES = "https://llm.test/v1/batches"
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


def sections_reply() -> str:
    return "\n\n".join(f"## {s.title}\n\nBody for {s.key}." for s in SECTIONS)


def llm_body(content: str) -> dict[str, Any]:
    return {
        "model": "test/model",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def exact(url: str) -> re.Pattern[str]:
    return re.compile(re.escape(url) + r"(\?.*)?$")


class DiscoveringGitLab:
    last_discovery_complete = True

    def __init__(self, repo: Repo) -> None:
        self._repo = repo

    async def discover(self) -> list[Repo]:
        return [self._repo]


@dataclass
class BatchEnv:
    settings: Settings
    repo: Repo
    head: str
    store: StateStore
    ov: OpenVikingClient
    pipeline: Pipeline
    submitted: list[dict[str, Any]] = field(default_factory=list)
    branch_calls: list[str] = field(default_factory=list)
    result_calls: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    uploads: list[bytes] = field(default_factory=list)


@pytest.fixture
def batch_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[BatchEnv]:
    monkeypatch.setenv("GITLAB_TOKEN", "gl-token")
    monkeypatch.setenv("LLM_API_KEY", "llm-key")
    monkeypatch.delenv("OPENVIKING_API_KEY", raising=False)
    monkeypatch.setattr(gitlab, "RETRY_BASE_DELAY", 0.0)

    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    for name, text in {
        "README.md": "# app\n",
        "src/main.py": "def main():\n    return 1\n",
    }.items():
        target = origin / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "init")
    head = git(origin, "rev-parse", "HEAD")

    settings = Settings(
        gitlab=GitLabSettings(url="https://gl.example.com", groups=[], repos=[PATH]),
        llm=LLMSettings(
            base_url="https://llm.test/v1",
            model="test/model",
            max_retries=0,
            reasoning_style="openrouter",
            mode="batch",
            batch=BatchSettings(min_requests=1),
        ),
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
    gl = GitLabClient(settings.gitlab)
    llm = LLMClient(settings.llm)
    ov = OpenVikingClient(settings.openviking)
    store = StateStore(settings.state.db_path)
    ignore = IgnoreMatcher(settings.ignore.all_patterns())
    pipeline = Pipeline(settings, gl, llm, ov, store, load_skill(None), ignore)
    instance = BatchEnv(
        settings=settings,
        repo=repo,
        head=head,
        store=store,
        ov=ov,
        pipeline=pipeline,
    )

    def branch(request: httpx.Request) -> httpx.Response:
        instance.branch_calls.append(str(request.url))
        commit = {"id": head, "short_id": head[:8], "title": "init", "message": "init"}
        return httpx.Response(200, json={"commit": commit})

    def submit(request: httpx.Request) -> httpx.Response:
        instance.submitted.append(json.loads(request.content))
        return httpx.Response(202, json={"id": "b1", "status": "validating"})

    def results(request: httpx.Request) -> httpx.Response:
        instance.result_calls.append(str(request.url))
        custom_id = instance.submitted[0]["requests"][0]["custom_id"]
        page = {
            "data": [
                {
                    "custom_id": custom_id,
                    "response": {"status_code": 200, "body": llm_body(sections_reply())},
                }
            ],
            "has_more": False,
            "next_cursor": None,
        }
        return httpx.Response(200, json=page)

    def delete(request: httpx.Request) -> httpx.Response:
        instance.deleted.append("b1")
        return httpx.Response(200, json={})

    def temp_upload(request: httpx.Request) -> httpx.Response:
        instance.uploads.append(request.content)
        return httpx.Response(200, json={"status": "ok", "result": {"temp_file_id": "tmp-1"}})

    def resources(request: httpx.Request) -> httpx.Response:
        root = instance.ov.repo_uri(repo)
        return httpx.Response(200, json={"status": "ok", "result": {"root_uri": root}})

    in_progress = {"id": "b1", "status": "in_progress"}
    completed = {
        "id": "b1",
        "status": "completed",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
    }

    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        router.get(exact(f"{GL}/projects/{PID}/repository/branches/main")).mock(side_effect=branch)
        router.get(exact(f"{GL}/projects/{PID}/languages")).mock(
            return_value=httpx.Response(200, json={"Python": 100.0})
        )
        router.post(exact(BATCHES)).mock(side_effect=submit)
        router.get(exact(f"{BATCHES}/b1")).mock(
            side_effect=[httpx.Response(200, json=in_progress), httpx.Response(200, json=completed)]
        )
        router.get(exact(f"{BATCHES}/b1/results")).mock(side_effect=results)
        router.delete(exact(f"{BATCHES}/b1")).mock(side_effect=delete)
        router.post(exact(f"{OV}/api/v1/resources/temp_upload")).mock(side_effect=temp_upload)
        router.post(exact(f"{OV}/api/v1/resources")).mock(side_effect=resources)
        try:
            yield instance
        finally:
            store.close()


async def test_batch_round_trip_publishes_through_real_pipeline(batch_env: BatchEnv) -> None:
    env = batch_env
    gate = scheduler.BatchGate()
    discovery = DiscoveringGitLab(env.repo)

    async with OpenRouterBatchClient(env.settings.llm) as batch:
        first = await scheduler.run_cycle(
            env.settings,
            gitlab=discovery,  # type: ignore[arg-type]
            ov=env.ov,
            store=env.store,
            pipeline=env.pipeline,
            batch=batch,
            gate=gate,
        )

        assert first.submitted == 1
        assert len(env.submitted) == 1
        body = env.submitted[0]
        assert list(body) == ["endpoint", "model", "completion_window", "requests"]
        assert body["endpoint"] == "/v1/chat/completions"
        assert body["model"] == "test/model"
        [row] = body["requests"]
        assert row["custom_id"] == f"{PID}:{env.head}"
        assert "stream" not in row["body"]
        job = env.store.get_pending(PID)
        assert job is not None
        assert job.batch_id == "b1"
        assert job.sha == env.head

        second = await scheduler.run_cycle(
            env.settings,
            gitlab=discovery,  # type: ignore[arg-type]
            ov=env.ov,
            store=env.store,
            pipeline=env.pipeline,
            batch=batch,
            gate=gate,
        )
        assert second.submitted == 0
        assert second.skipped == 1
        assert len(env.submitted) == 1
        assert len(env.branch_calls) == 1

        await scheduler.collect_batches(
            env.settings,
            pipeline=env.pipeline,
            store=env.store,
            batch=batch,
            gate=gate,
        )
        assert env.result_calls == []
        assert env.store.get_pending(PID) is not None

        await scheduler.collect_batches(
            env.settings,
            pipeline=env.pipeline,
            store=env.store,
            batch=batch,
            gate=gate,
        )

    assert len(env.result_calls) == 1
    assert len(env.uploads) == 1
    assert len(SECTIONS) == 8
    for section in SECTIONS:
        assert f"{section.key}.md".encode() in env.uploads[0]

    state = env.store.get(PID)
    assert state is not None
    assert state.last_status == "ok"
    assert state.last_sha == env.head
    assert set(state.sections) == {s.key for s in SECTIONS}
    assert env.store.pending_batches() == []
    assert env.deleted == ["b1"]
