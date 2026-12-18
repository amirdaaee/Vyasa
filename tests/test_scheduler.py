import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from vyasa import scheduler
from vyasa.config import (
    GitLabSettings,
    OpenVikingSettings,
    ScheduleSettings,
    Settings,
    StateSettings,
)
from vyasa.errors import OpenVikingError
from vyasa.health import heartbeat_path
from vyasa.models import Repo, RepoState
from vyasa.pipeline import Outcome, RepoResult
from vyasa.scheduler import Runtime, run_cycle, run_forever
from vyasa.state import StateStore


def make_repo(pid: int) -> Repo:
    return Repo(
        project_id=pid,
        path_with_namespace=f"grp/r{pid}",
        name=f"r{pid}",
        default_branch="main",
        http_url_to_repo=f"https://gl.example.com/grp/r{pid}.git",
        web_url=f"https://gl.example.com/grp/r{pid}",
    )


class FakeGitLab:
    def __init__(
        self,
        repos: list[Repo],
        *,
        complete: bool = True,
        on_discover: object = None,
    ) -> None:
        self._repos = repos
        self.last_discovery_complete = complete
        self._on_discover = on_discover

    async def discover(self) -> list[Repo]:
        if callable(self._on_discover):
            self._on_discover()
        return list(self._repos)


class FakePipeline:
    def __init__(self, outcomes: dict[int, Outcome] | None = None, delay: float = 0.0) -> None:
        self.outcomes = outcomes or {}
        self.delay = delay
        self.calls: list[int] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def process_repo(self, repo: Repo) -> RepoResult:
        self.calls.append(repo.project_id)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1
        return RepoResult(
            repo=repo,
            outcome=self.outcomes.get(repo.project_id, Outcome.FULL),
            sha="abc",
            prompt_tokens=3,
            completion_tokens=2,
            cost_usd=0.5,
        )


class FakeOV:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.deleted: list[str] = []

    async def delete_uri(self, uri: str) -> None:
        if self.fail:
            raise OpenVikingError("unavailable")
        self.deleted.append(uri)


def make_settings(tmp_path: Path, **schedule: object) -> Settings:
    return Settings(
        gitlab=GitLabSettings(url="https://gl.example.com", groups=["grp"]),
        openviking=OpenVikingSettings(url="http://ov.test", delete_removed=True),
        schedule=ScheduleSettings(**schedule),
        state=StateSettings(data_dir=str(tmp_path)),
    )


def seed(store: StateStore, pid: int, uri: str | None) -> None:
    store.save(
        RepoState(
            project_id=pid,
            path_with_namespace=f"grp/r{pid}",
            last_sha="sha",
            skill_hash=None,
            model_hash=None,
            sections={},
            last_full_at=None,
            incremental_count=0,
            last_ingested_at=None,
            last_status="ok",
            last_error=None,
            ov_uri=uri,
        )
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[StateStore]:
    instance = StateStore(tmp_path / "vyasa.db")
    yield instance
    instance.close()


async def test_cycle_tallies_outcomes_and_records_run(tmp_path: Path, store: StateStore) -> None:
    repos = [make_repo(pid) for pid in range(1, 6)]
    outcomes = {
        1: Outcome.FULL,
        2: Outcome.INCREMENTAL,
        3: Outcome.NO_CHANGES,
        4: Outcome.SKIPPED,
        5: Outcome.ERROR,
    }
    pipeline = FakePipeline(outcomes)
    settings = make_settings(tmp_path)

    stats = await run_cycle(
        settings,
        gitlab=FakeGitLab(repos),
        ov=FakeOV(),
        store=store,
        pipeline=pipeline,
    )

    assert stats.total == 5
    assert stats.ingested_full == 1
    assert stats.ingested_incremental == 1
    assert stats.no_changes == 1
    assert stats.skipped == 1
    assert stats.errors == 1
    assert stats.prompt_tokens == 15
    assert stats.cost_usd == pytest.approx(2.5)
    run = store.last_runs(1)[0]
    assert run["finished_at"] is not None
    assert run["errors"] == 1


async def test_concurrency_is_bounded(tmp_path: Path, store: StateStore) -> None:
    pipeline = FakePipeline(delay=0.01)
    settings = make_settings(tmp_path, concurrency=2)

    await run_cycle(
        settings,
        gitlab=FakeGitLab([make_repo(pid) for pid in range(1, 7)]),
        ov=FakeOV(),
        store=store,
        pipeline=pipeline,
    )

    assert sorted(pipeline.calls) == list(range(1, 7))
    assert pipeline.max_in_flight == 2


async def test_removed_repos_are_deleted_when_discovery_complete(
    tmp_path: Path, store: StateStore
) -> None:
    seed(store, 1, "uri-1")
    seed(store, 2, "uri-2")
    seed(store, 9, "uri-9")
    ov = FakeOV()

    await run_cycle(
        make_settings(tmp_path),
        gitlab=FakeGitLab([make_repo(1), make_repo(2)], complete=True),
        ov=ov,
        store=store,
        pipeline=FakePipeline(),
    )

    assert ov.deleted == ["uri-9"]
    assert store.get(9) is None
    assert store.get(1) is not None


async def test_removed_repos_kept_when_discovery_incomplete(
    tmp_path: Path, store: StateStore
) -> None:
    seed(store, 1, "uri-1")
    seed(store, 9, "uri-9")
    ov = FakeOV()

    await run_cycle(
        make_settings(tmp_path),
        gitlab=FakeGitLab([make_repo(1)], complete=False),
        ov=ov,
        store=store,
        pipeline=FakePipeline(),
    )

    assert ov.deleted == []
    assert store.get(9) is not None


async def test_empty_discovery_never_deletes(tmp_path: Path, store: StateStore) -> None:
    seed(store, 1, "uri-1")
    ov = FakeOV()

    await run_cycle(
        make_settings(tmp_path),
        gitlab=FakeGitLab([], complete=True),
        ov=ov,
        store=store,
        pipeline=FakePipeline(),
    )

    assert ov.deleted == []
    assert store.get(1) is not None


async def test_failed_delete_keeps_state_for_retry(tmp_path: Path, store: StateStore) -> None:
    seed(store, 9, "uri-9")

    stats = await run_cycle(
        make_settings(tmp_path),
        gitlab=FakeGitLab([make_repo(1)], complete=True),
        ov=FakeOV(fail=True),
        store=store,
        pipeline=FakePipeline(),
    )

    assert stats.errors == 0
    assert store.get(9) is not None


async def test_stop_requested_skips_remaining_repos(tmp_path: Path, store: StateStore) -> None:
    stop = asyncio.Event()
    stop.set()
    pipeline = FakePipeline()

    stats = await run_cycle(
        make_settings(tmp_path),
        gitlab=FakeGitLab([make_repo(pid) for pid in range(1, 4)]),
        ov=FakeOV(),
        store=store,
        pipeline=pipeline,
        stop=stop,
    )

    assert pipeline.calls == []
    assert stats.skipped == 3


async def test_wait_reports_stop_and_timeout() -> None:
    stop = asyncio.Event()
    assert await scheduler._wait(stop, 0.01) is True
    stop.set()
    assert await scheduler._wait(stop, 10) is False
    assert await scheduler._wait(stop, -1) is False


async def test_run_forever_runs_cycle_and_writes_heartbeat(
    tmp_path: Path, store: StateStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = asyncio.Event()
    pipeline = FakePipeline()
    runtime = Runtime(
        gitlab=FakeGitLab([make_repo(1)], on_discover=stop.set),  # type: ignore[arg-type]
        llm=None,  # type: ignore[arg-type]
        ov=FakeOV(),  # type: ignore[arg-type]
        store=store,
        pipeline=pipeline,  # type: ignore[arg-type]
    )

    @contextlib.asynccontextmanager
    async def fake_open_runtime(settings: Settings) -> AsyncIterator[Runtime]:
        yield runtime

    monkeypatch.setattr(scheduler, "open_runtime", fake_open_runtime)
    settings = make_settings(tmp_path)

    await asyncio.wait_for(run_forever(settings, stop), timeout=5)

    assert heartbeat_path(tmp_path).exists()
    run = store.last_runs(1)[0]
    assert run["finished_at"] is not None
