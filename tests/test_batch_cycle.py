import asyncio
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from vyasa import scheduler
from vyasa.config import (
    GitLabSettings,
    LLMSettings,
    OpenVikingSettings,
    Settings,
    StateSettings,
)
from vyasa.errors import LLMError
from vyasa.llm.batch import BatchCreditError, BatchResult, BatchStatus, BatchTooLargeError
from vyasa.models import LLMResult, Repo
from vyasa.pipeline import Outcome, PreparedRequest, RepoResult
from vyasa.state import PendingJob, StateStore

NOW_ISO = datetime.now(UTC).isoformat()
OLD_ISO = "2020-01-01T00:00:00+00:00"


def make_repo(pid: int) -> Repo:
    return Repo(
        project_id=pid,
        path_with_namespace=f"grp/r{pid}",
        name=f"r{pid}",
        default_branch="main",
        http_url_to_repo=f"https://gl.example.com/grp/r{pid}.git",
        web_url=f"https://gl.example.com/grp/r{pid}",
    )


def make_prepared(repo: Repo) -> PreparedRequest:
    return PreparedRequest(
        repo=repo,
        mode=Outcome.FULL,
        sha=f"sha{repo.project_id}",
        from_sha=None,
        system="s",
        user="u",
        languages={"Python": 1.0},
        skill_hash="skill",
        model_hash="model",
    )


def make_llm_result() -> LLMResult:
    return LLMResult(
        content="x", model="m", prompt_tokens=1, completion_tokens=1, reasoning_tokens=0
    )


class FakeGitLab:
    last_discovery_complete = True

    def __init__(self, repos: list[Repo]) -> None:
        self._repos = repos

    async def discover(self) -> list[Repo]:
        return list(self._repos)


class FakePipeline:
    def __init__(self) -> None:
        self.runs: list[int] = []
        self.finalized: list[int] = []
        self.stale: str | None = None

    async def prepare(self, repo: Repo) -> PreparedRequest:
        return make_prepared(repo)

    def request_body(self, prepared: PreparedRequest, *, for_batch: bool) -> dict[str, Any]:
        return {"model": "m", "messages": [], "pid": prepared.repo.project_id}

    async def run(self, prepared: PreparedRequest, *, started: float | None = None) -> RepoResult:
        self.runs.append(prepared.repo.project_id)
        return RepoResult(repo=prepared.repo, outcome=Outcome.FULL, sha=prepared.sha)

    def rebuild(self, job: PendingJob) -> PreparedRequest:
        return PreparedRequest(
            repo=job.repo,
            mode=Outcome(job.mode),
            sha=job.sha,
            from_sha=job.from_sha,
            system="",
            user="",
            languages=job.languages,
            skill_hash=job.skill_hash,
            model_hash=job.model_hash,
        )

    def stale_reason(self, prepared: PreparedRequest) -> str | None:
        return self.stale

    async def finalize(
        self, prepared: PreparedRequest, result: LLMResult, *, started: float | None = None
    ) -> RepoResult:
        self.finalized.append(prepared.repo.project_id)
        return RepoResult(repo=prepared.repo, outcome=Outcome.FULL, sha=prepared.sha)


class FakeBatch:
    def __init__(self) -> None:
        self.submissions: list[list[str]] = []
        self.statuses: dict[str, BatchStatus] = {}
        self.rows: dict[str, list[BatchResult]] = {}
        self.get_calls: list[str] = []
        self.cancelled: list[str] = []
        self.cancel_ok = True
        self.deleted: list[str] = []
        self.too_large_above: int | None = None
        self.credit_error = False

    async def submit(self, requests: list[tuple[str, dict[str, Any]]]) -> str:
        if self.credit_error:
            raise BatchCreditError("OpenRouter batch submit needs more credit (HTTP 402)")
        if self.too_large_above is not None and len(requests) > self.too_large_above:
            raise BatchTooLargeError("too many requests")
        self.submissions.append([cid for cid, _ in requests])
        return f"batch-{len(self.submissions)}"

    async def get(self, batch_id: str) -> BatchStatus:
        self.get_calls.append(batch_id)
        return self.statuses.get(batch_id, status(batch_id, "in_progress"))

    async def iter_results(self, batch_id: str) -> AsyncIterator[BatchResult]:
        for row in self.rows.get(batch_id, []):
            yield row

    async def cancel(self, batch_id: str) -> bool:
        self.cancelled.append(batch_id)
        return self.cancel_ok

    async def delete(self, batch_id: str) -> None:
        self.deleted.append(batch_id)


def status(batch_id: str, value: str) -> BatchStatus:
    return BatchStatus(
        batch_id=batch_id,
        status=value,
        error=None,
        cost_usd=0.01,
        prompt_tokens=10,
        completion_tokens=5,
    )


def make_settings(tmp_path: Path, **batch: Any) -> Settings:
    return Settings(
        gitlab=GitLabSettings(url="https://gl.example.com", groups=["grp"]),
        openviking=OpenVikingSettings(url="http://ov.test"),
        llm=LLMSettings(mode="batch", batch=batch),
        state=StateSettings(data_dir=str(tmp_path)),
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[StateStore]:
    instance = StateStore(tmp_path / "vyasa.db")
    yield instance
    instance.close()


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def batch() -> FakeBatch:
    return FakeBatch()


async def cycle(
    settings: Settings,
    repos: list[Repo],
    store: StateStore,
    pipeline: FakePipeline,
    batch: FakeBatch,
    gate: scheduler.BatchGate | None = None,
) -> Any:
    return await scheduler.run_cycle(
        settings,
        gitlab=FakeGitLab(repos),  # type: ignore[arg-type]
        ov=None,  # type: ignore[arg-type]
        store=store,
        pipeline=pipeline,  # type: ignore[arg-type]
        batch=batch,  # type: ignore[arg-type]
        gate=gate,
    )


async def collect(
    settings: Settings,
    store: StateStore,
    pipeline: FakePipeline,
    batch: FakeBatch,
    gate: scheduler.BatchGate | None = None,
) -> None:
    await scheduler.collect_batches(
        settings,
        pipeline=pipeline,  # type: ignore[arg-type]
        store=store,
        batch=batch,  # type: ignore[arg-type]
        gate=gate,
    )


def seed_job(store: StateStore, pid: int, batch_id: str, submitted_at: str = NOW_ISO) -> None:
    repo = make_repo(pid)
    store.save_pending(
        PendingJob(
            project_id=pid,
            batch_id=batch_id,
            custom_id=f"{pid}:sha{pid}",
            mode="full",
            sha=f"sha{pid}",
            from_sha=None,
            repo=repo,
            request_body={},
            previous_sections={},
            languages={},
            skill_hash="skill",
            model_hash="model",
            submitted_at=submitted_at,
        )
    )


async def test_below_min_requests_runs_sync(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    stats = await cycle(settings, [make_repo(1), make_repo(2)], store, pipeline, batch)

    assert batch.submissions == []
    assert sorted(pipeline.runs) == [1, 2]
    assert stats.submitted == 0


async def test_submits_one_batch_and_skips_pending_repos(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path, min_requests=2)
    repos = [make_repo(i) for i in range(1, 4)]

    stats = await cycle(settings, repos, store, pipeline, batch)

    assert len(batch.submissions) == 1
    assert len(store.pending_batches()) == 3
    assert stats.submitted == 3
    assert pipeline.runs == []

    again = await cycle(settings, repos, store, pipeline, batch)
    assert len(batch.submissions) == 1
    assert again.skipped == 3


async def test_splits_group_on_413(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path, min_requests=2)
    batch.too_large_above = 2
    repos = [make_repo(i) for i in range(1, 6)]

    await cycle(settings, repos, store, pipeline, batch)

    assert all(len(group) <= 2 for group in batch.submissions)
    assert sum(len(group) for group in batch.submissions) == 5
    assert len(store.pending_batches()) == 5


async def test_insufficient_credit_leaves_state_and_counts_errors(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path, min_requests=1)
    batch.credit_error = True

    stats = await cycle(
        settings, [make_repo(1), make_repo(2), make_repo(3)], store, pipeline, batch
    )

    assert stats.errors == 3
    assert stats.submitted == 0
    assert store.pending_batches() == []
    assert store.get(1) is None
    assert pipeline.runs == []


async def test_completed_batch_finalizes_and_clears_jobs(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")
    seed_job(store, 2, "b1")
    batch.statuses["b1"] = status("b1", "completed")
    batch.rows["b1"] = [
        BatchResult(custom_id="2:sha2", result=make_llm_result()),
        BatchResult(custom_id="1:sha1", result=make_llm_result()),
    ]

    await collect(settings, store, pipeline, batch)

    assert sorted(pipeline.finalized) == [1, 2]
    assert store.pending_batches() == []
    assert batch.deleted == ["b1"]
    assert pipeline.runs == []


async def test_row_error_falls_back_to_sync(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")
    seed_job(store, 2, "b1")
    batch.statuses["b1"] = status("b1", "completed")
    batch.rows["b1"] = [
        BatchResult(custom_id="1:sha1", result=make_llm_result()),
        BatchResult(custom_id="2:sha2", error="max_tokens is greater than the model limit"),
    ]

    await collect(settings, store, pipeline, batch)

    assert pipeline.finalized == [1]
    assert pipeline.runs == [2]
    assert store.pending_batches() == []


async def test_expired_batch_with_next_cycle_fallback_defers(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path, fallback="next_cycle")
    seed_job(store, 1, "b1")
    batch.statuses["b1"] = status("b1", "expired")

    await collect(settings, store, pipeline, batch)

    assert pipeline.runs == []
    assert pipeline.finalized == []
    assert store.pending_batches() == []


async def test_expired_batch_falls_back_to_sync_by_default(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")
    batch.statuses["b1"] = status("b1", "expired")

    await collect(settings, store, pipeline, batch)

    assert pipeline.runs == [1]


async def test_stale_result_is_discarded(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")
    pipeline.stale = "model changed"
    batch.statuses["b1"] = status("b1", "completed")
    batch.rows["b1"] = [BatchResult(custom_id="1:sha1", result=make_llm_result())]

    await collect(settings, store, pipeline, batch)

    assert pipeline.finalized == []
    assert store.pending_batches() == []


async def test_running_batch_past_max_wait_is_cancelled_and_falls_back(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1", submitted_at=OLD_ISO)
    batch.statuses["b1"] = status("b1", "in_progress")

    await collect(settings, store, pipeline, batch)

    assert batch.cancelled == ["b1"]
    assert pipeline.runs == [1]
    assert store.pending_batches() == []


async def test_uncancellable_batch_past_max_wait_is_deleted_and_results_ignored(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1", submitted_at=OLD_ISO)
    batch.cancel_ok = False
    batch.statuses["b1"] = status("b1", "in_progress")
    batch.rows["b1"] = [BatchResult(custom_id="1:sha1", result=make_llm_result())]

    await collect(settings, store, pipeline, batch)

    assert batch.cancelled == ["b1"]
    assert batch.deleted == ["b1"]
    assert pipeline.finalized == []
    assert pipeline.runs == [1]
    assert store.pending_batches() == []


async def test_running_batch_within_max_wait_is_left_alone(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")
    batch.statuses["b1"] = status("b1", "in_progress")

    await collect(settings, store, pipeline, batch)

    assert batch.cancelled == []
    assert len(store.pending_batches()) == 1


async def test_status_error_keeps_jobs_pending(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")

    async def broken(batch_id: str) -> BatchStatus:
        raise LLMError("HTTP 503")

    batch.get = broken  # type: ignore[method-assign]

    await collect(settings, store, pipeline, batch)

    assert len(store.pending_batches()) == 1


async def test_pending_for_undiscovered_repo_is_dropped_before_collect(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")
    seed_job(store, 2, "b1")
    batch.statuses["b1"] = status("b1", "completed")
    batch.rows["b1"] = [
        BatchResult(custom_id="1:sha1", result=make_llm_result()),
        BatchResult(custom_id="2:sha2", result=make_llm_result()),
    ]
    gate = scheduler.BatchGate()

    await cycle(settings, [make_repo(2)], store, pipeline, batch, gate=gate)
    assert store.get_pending(1) is None
    assert store.get_pending(2) is not None

    await collect(settings, store, pipeline, batch, gate=gate)

    assert pipeline.finalized == [2]
    assert store.pending_batches() == []


async def test_late_result_for_removed_repo_is_never_published(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path)
    seed_job(store, 1, "b1")
    seed_job(store, 2, "b1")
    batch.statuses["b1"] = status("b1", "completed")
    batch.rows["b1"] = [
        BatchResult(custom_id="1:sha1", result=make_llm_result()),
        BatchResult(custom_id="2:sha2", result=make_llm_result()),
    ]
    gate = scheduler.BatchGate(discovered={2})

    await collect(settings, store, pipeline, batch, gate=gate)

    assert pipeline.finalized == [2]
    assert store.get_pending(1) is None
    assert store.pending_batches() == []


async def test_poll_waits_for_running_batch_cycle(
    tmp_path: Path, store: StateStore, pipeline: FakePipeline, batch: FakeBatch
) -> None:
    settings = make_settings(tmp_path, min_requests=1)
    gate = scheduler.BatchGate()
    seed_job(store, 1, "b1")
    entered = asyncio.Event()
    release = asyncio.Event()
    prepare = pipeline.prepare

    async def held_prepare(repo: Repo) -> PreparedRequest:
        entered.set()
        await release.wait()
        return await prepare(repo)

    pipeline.prepare = held_prepare  # type: ignore[method-assign]

    cycle_task = asyncio.create_task(
        cycle(settings, [make_repo(1), make_repo(2)], store, pipeline, batch, gate=gate)
    )
    await entered.wait()
    poll_task = asyncio.create_task(collect(settings, store, pipeline, batch, gate=gate))
    for _ in range(5):
        await asyncio.sleep(0)

    assert batch.get_calls == []
    release.set()
    await asyncio.gather(cycle_task, poll_task)

    assert "b1" in batch.get_calls
