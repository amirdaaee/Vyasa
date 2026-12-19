import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from vyasa.config import Settings
from vyasa.errors import LLMError, VyasaError
from vyasa.health import heartbeat_path, touch_heartbeat
from vyasa.llm import LLMClient, load_skill
from vyasa.llm.batch import (
    BatchCreditError,
    BatchResult,
    BatchTooLargeError,
    OpenRouterBatchClient,
    request_row_bytes,
)
from vyasa.log import get_logger
from vyasa.memory import OpenVikingClient
from vyasa.models import LLMResult, Repo
from vyasa.pipeline import Outcome, Pipeline, PreparedRequest, RepoResult
from vyasa.repos import GitLabClient, IgnoreMatcher, remove_tree
from vyasa.state import PendingJob, RunStats, StateStore

SHUTDOWN_GRACE_SECONDS = 300.0
HEARTBEAT_PERIOD_SECONDS = 60.0
ENVELOPE_RESERVE_BYTES = 1024
TERMINAL_BATCH_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})

log = get_logger(__name__)


@dataclass(slots=True)
class BatchGate:
    """Serializes batch submit and collect so a repo is never processed twice at once.

    `discovered` is the project id set from the last complete discovery, or None before one.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    discovered: set[int] | None = None


@dataclass(slots=True)
class Runtime:
    gitlab: GitLabClient
    llm: LLMClient
    ov: OpenVikingClient
    store: StateStore
    pipeline: Pipeline
    batch: OpenRouterBatchClient | None = None
    gate: BatchGate = field(default_factory=BatchGate)


@contextlib.asynccontextmanager
async def open_runtime(settings: Settings) -> AsyncIterator[Runtime]:
    settings.llm.api_key()
    skill = load_skill(settings.skill.path)
    ignore = IgnoreMatcher(settings.ignore.all_patterns())
    store = StateStore(settings.state.db_path)
    work_dir = settings.state.work_dir
    remove_tree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        async with (
            GitLabClient(settings.gitlab) as gitlab,
            LLMClient(settings.llm) as llm,
            OpenRouterBatchClient(settings.llm) as batch,
            OpenVikingClient(settings.openviking) as ov,
        ):
            pipeline = Pipeline(settings, gitlab, llm, ov, store, skill, ignore)
            yield Runtime(
                gitlab=gitlab, llm=llm, ov=ov, store=store, pipeline=pipeline, batch=batch
            )
    finally:
        store.close()


def _tally(stats: RunStats, result: RepoResult) -> None:
    outcome = result.outcome
    if outcome is Outcome.FULL:
        stats.ingested_full += 1
    elif outcome is Outcome.INCREMENTAL:
        stats.ingested_incremental += 1
    elif outcome is Outcome.NO_CHANGES:
        stats.no_changes += 1
    elif outcome is Outcome.SKIPPED:
        stats.skipped += 1
    else:
        stats.errors += 1
    stats.prompt_tokens += result.prompt_tokens
    stats.completion_tokens += result.completion_tokens
    stats.cost_usd += result.cost_usd


async def _delete_removed(ov: OpenVikingClient, store: StateStore, discovered: set[int]) -> int:
    removed = 0
    for state in store.all():
        if state.project_id in discovered:
            continue
        try:
            if state.ov_uri:
                await ov.delete_uri(state.ov_uri)
        except VyasaError as exc:
            log.error("delete_removed_failed", repo=state.path_with_namespace, error=str(exc))
            continue
        store.delete(state.project_id)
        removed += 1
        log.info("repo_removed", repo=state.path_with_namespace, uri=state.ov_uri)
    return removed


async def _each_bounded[T](
    concurrency: int,
    items: list[T],
    work: Callable[[T], Awaitable[None]],
    stop: asyncio.Event | None,
    stats: RunStats,
) -> None:
    semaphore = asyncio.Semaphore(concurrency)

    async def guarded(item: T) -> None:
        async with semaphore:
            if stop is not None and stop.is_set():
                stats.skipped += 1
                return
            await work(item)

    async with asyncio.TaskGroup() as group:
        for item in items:
            group.create_task(guarded(item))


def _custom_id(prepared: PreparedRequest) -> str:
    return f"{prepared.repo.project_id}:{prepared.sha}"


def _pack(
    items: list[tuple[str, dict, PreparedRequest]], max_bytes: int
) -> list[list[tuple[str, dict, PreparedRequest]]]:
    groups: list[list[tuple[str, dict, PreparedRequest]]] = []
    current: list[tuple[str, dict, PreparedRequest]] = []
    size = ENVELOPE_RESERVE_BYTES
    for item in items:
        cost = request_row_bytes(item[0], item[1])
        if current and size + cost > max_bytes:
            groups.append(current)
            current = []
            size = ENVELOPE_RESERVE_BYTES
        current.append(item)
        size += cost
    if current:
        groups.append(current)
    return groups


def _elapsed(submitted_at: str) -> timedelta:
    return datetime.now(UTC) - datetime.fromisoformat(submitted_at)


async def _fallback(
    settings: Settings,
    pipeline: Pipeline,
    stats: RunStats,
    repo: Repo,
    reason: str,
    prepared: PreparedRequest | None = None,
) -> None:
    if settings.llm.batch.fallback == "next_cycle":
        log.info("batch_fallback_deferred", repo=repo.path_with_namespace, reason=reason)
        return
    log.warning("batch_fallback_sync", repo=repo.path_with_namespace, reason=reason)
    if prepared is None:
        outcome = await pipeline.prepare(repo)
        if isinstance(outcome, RepoResult):
            _tally(stats, outcome)
            return
        prepared = outcome
    _tally(stats, await pipeline.run(prepared))


async def _run_sync(
    settings: Settings,
    pipeline: Pipeline,
    prepared: list[PreparedRequest],
    stats: RunStats,
    stop: asyncio.Event | None,
) -> None:
    async def work(item: PreparedRequest) -> None:
        _tally(stats, await pipeline.run(item))

    await _each_bounded(settings.schedule.concurrency, prepared, work, stop, stats)


async def _submit_group(
    group: list[tuple[str, dict, PreparedRequest]],
    *,
    settings: Settings,
    pipeline: Pipeline,
    store: StateStore,
    batch: OpenRouterBatchClient,
    stats: RunStats,
) -> None:
    try:
        batch_id = await batch.submit([(cid, body) for cid, body, _ in group])
    except BatchTooLargeError as exc:
        if len(group) == 1:
            _, _, only = group[0]
            await _fallback(settings, pipeline, stats, only.repo, f"request too large: {exc}", only)
            return
        middle = len(group) // 2
        await _submit_group(
            group[:middle],
            settings=settings,
            pipeline=pipeline,
            store=store,
            batch=batch,
            stats=stats,
        )
        await _submit_group(
            group[middle:],
            settings=settings,
            pipeline=pipeline,
            store=store,
            batch=batch,
            stats=stats,
        )
        return
    except BatchCreditError:
        raise
    except LLMError as exc:
        log.error("batch_submit_failed", requests=len(group), error=str(exc))
        for _, _, prepared in group:
            await _fallback(
                settings, pipeline, stats, prepared.repo, "batch submit failed", prepared
            )
        return

    submitted_at = datetime.now(UTC).isoformat()
    for cid, body, prepared in group:
        state = store.get(prepared.repo.project_id)
        store.save_pending(
            PendingJob(
                project_id=prepared.repo.project_id,
                batch_id=batch_id,
                custom_id=cid,
                mode=prepared.mode.value,
                sha=prepared.sha,
                from_sha=prepared.from_sha,
                repo=prepared.repo,
                request_body=body,
                previous_sections=dict(state.sections) if state else {},
                languages=prepared.languages,
                skill_hash=prepared.skill_hash,
                model_hash=prepared.model_hash,
                submitted_at=submitted_at,
            )
        )
    stats.submitted += len(group)
    log.info("batch_submitted", batch_id=batch_id, requests=len(group))


async def _batch_cycle(
    settings: Settings,
    repos: list[Repo],
    *,
    pipeline: Pipeline,
    store: StateStore,
    batch: OpenRouterBatchClient,
    stats: RunStats,
    stop: asyncio.Event | None,
) -> None:
    prepared: list[PreparedRequest] = []

    async def prepare_one(repo: Repo) -> None:
        if store.get_pending(repo.project_id) is not None:
            stats.skipped += 1
            log.info("repo_skipped", repo=repo.path_with_namespace, reason="batch pending")
            return
        outcome = await pipeline.prepare(repo)
        if isinstance(outcome, RepoResult):
            _tally(stats, outcome)
        else:
            prepared.append(outcome)

    await _each_bounded(settings.schedule.concurrency, repos, prepare_one, stop, stats)
    if not prepared:
        return

    cfg = settings.llm.batch
    if len(prepared) < cfg.min_requests:
        log.info("batch_below_minimum", requests=len(prepared), min_requests=cfg.min_requests)
        await _run_sync(settings, pipeline, prepared, stats, stop)
        return

    items = [
        (_custom_id(item), pipeline.request_body(item, for_batch=True), item) for item in prepared
    ]
    groups = _pack(items, cfg.max_batch_bytes)
    for index, group in enumerate(groups):
        if stop is not None and stop.is_set():
            break
        try:
            await _submit_group(
                group,
                settings=settings,
                pipeline=pipeline,
                store=store,
                batch=batch,
                stats=stats,
            )
        except BatchCreditError as exc:
            unsubmitted = sum(len(rest) for rest in groups[index:])
            stats.errors += unsubmitted
            log.error(
                "batch_insufficient_credit",
                requests=unsubmitted,
                error=str(exc),
                hint="add credit to the OpenRouter account; repos are retried next cycle",
            )
            return


async def _finalize_job(
    pipeline: Pipeline, store: StateStore, job: PendingJob, result: LLMResult
) -> None:
    try:
        prepared = pipeline.rebuild(job)
        reason = pipeline.stale_reason(prepared)
        if reason is not None:
            log.warning("batch_result_discarded", repo=job.repo.path_with_namespace, reason=reason)
            return
        await pipeline.finalize(prepared, result)
    finally:
        store.delete_pending(job.project_id)


async def _settle(
    settings: Settings,
    pipeline: Pipeline,
    store: StateStore,
    batch: OpenRouterBatchClient,
    batch_id: str,
    jobs: list[PendingJob],
    status_name: str,
    cost_usd: float | None,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    rows: dict[str, BatchResult] = {}
    if status_name == "completed":
        async for row in batch.iter_results(batch_id):
            rows[row.custom_id] = row
    log.info(
        "batch_collected",
        batch_id=batch_id,
        status=status_name,
        requests=len(jobs),
        results=len(rows),
        cost_usd=round(cost_usd or 0.0, 6),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    for job in jobs:
        row = rows.get(job.custom_id)
        if row is not None and row.result is not None:
            await _finalize_job(pipeline, store, job, row.result)
            continue
        reason = row.error if row is not None and row.error else f"batch {status_name}"
        store.delete_pending(job.project_id)
        await _fallback(settings, pipeline, RunStats(), job.repo, reason)

    try:
        await batch.delete(batch_id)
    except LLMError as exc:
        log.warning("batch_delete_failed", batch_id=batch_id, error=str(exc))


def _drop_removed(store: StateStore, jobs: list[PendingJob], gate: BatchGate) -> list[PendingJob]:
    if gate.discovered is None:
        return jobs
    kept: list[PendingJob] = []
    for job in jobs:
        if job.project_id in gate.discovered:
            kept.append(job)
            continue
        store.delete_pending(job.project_id)
        log.warning(
            "batch_job_dropped",
            repo=job.repo.path_with_namespace,
            reason="repo no longer discovered",
        )
    return kept


def _track_discovery(
    gitlab: GitLabClient, repos: list[Repo], store: StateStore, gate: BatchGate
) -> None:
    if not gitlab.last_discovery_complete:
        return
    if not repos:
        log.warning("batch_prune_skipped", reason="discovery returned no repos")
        return
    gate.discovered = {repo.project_id for repo in repos}
    _drop_removed(store, store.pending_batches(), gate)


async def _abandon(batch: OpenRouterBatchClient, batch_id: str) -> None:
    try:
        cancelled = await batch.cancel(batch_id)
    except LLMError as exc:
        log.warning("batch_cancel_failed", batch_id=batch_id, error=str(exc))
        cancelled = False
    if not cancelled:
        log.warning(
            "batch_may_still_bill",
            batch_id=batch_id,
            note="provider did not cancel; the batch is deleted and its results are ignored",
        )
    try:
        await batch.delete(batch_id)
    except LLMError as exc:
        log.warning("batch_delete_failed", batch_id=batch_id, error=str(exc))


async def collect_batches(
    settings: Settings,
    *,
    pipeline: Pipeline,
    store: StateStore,
    batch: OpenRouterBatchClient,
    gate: BatchGate | None = None,
) -> None:
    active = gate or BatchGate()
    async with active.lock:
        await _collect_locked(settings, pipeline=pipeline, store=store, batch=batch, gate=active)


async def _collect_locked(
    settings: Settings,
    *,
    pipeline: Pipeline,
    store: StateStore,
    batch: OpenRouterBatchClient,
    gate: BatchGate,
) -> None:
    groups: dict[str, list[PendingJob]] = {}
    for job in store.pending_batches():
        groups.setdefault(job.batch_id, []).append(job)

    cfg = settings.llm.batch
    for batch_id, pending in groups.items():
        jobs = _drop_removed(store, pending, gate)
        if not jobs:
            continue
        try:
            status = await batch.get(batch_id)
        except LLMError as exc:
            log.warning("batch_status_failed", batch_id=batch_id, error=str(exc))
            continue

        if status.status not in TERMINAL_BATCH_STATUSES:
            if _elapsed(jobs[0].submitted_at) <= cfg.max_wait:
                log.info("batch_pending", batch_id=batch_id, status=status.status)
                continue
            log.warning("batch_timed_out", batch_id=batch_id, status=status.status)
            await _abandon(batch, batch_id)
            for job in jobs:
                store.delete_pending(job.project_id)
                await _fallback(settings, pipeline, RunStats(), job.repo, "batch exceeded max_wait")
            continue

        await _settle(
            settings,
            pipeline,
            store,
            batch,
            batch_id,
            jobs,
            status.status,
            status.cost_usd,
            status.prompt_tokens,
            status.completion_tokens,
        )


async def run_cycle(
    settings: Settings,
    *,
    gitlab: GitLabClient,
    ov: OpenVikingClient,
    store: StateStore,
    pipeline: Pipeline,
    batch: OpenRouterBatchClient | None = None,
    gate: BatchGate | None = None,
    stop: asyncio.Event | None = None,
) -> RunStats:
    stats = RunStats()
    started = time.monotonic()
    run_id = store.start_run()
    try:
        repos = await gitlab.discover()
        stats.total = len(repos)
        if settings.llm.mode == "batch":
            if batch is None:
                raise VyasaError("llm.mode is batch but no batch client was provided")
            active = gate or BatchGate()
            async with active.lock:
                _track_discovery(gitlab, repos, store, active)
                await _batch_cycle(
                    settings,
                    repos,
                    pipeline=pipeline,
                    store=store,
                    batch=batch,
                    stats=stats,
                    stop=stop,
                )
        else:

            async def process_one(repo: Repo) -> None:
                _tally(stats, await pipeline.process_repo(repo))

            await _each_bounded(settings.schedule.concurrency, repos, process_one, stop, stats)

        if settings.openviking.delete_removed and gitlab.last_discovery_complete:
            if repos:
                await _delete_removed(ov, store, {repo.project_id for repo in repos})
            else:
                log.warning("delete_removed_skipped", reason="discovery returned no repos")
    finally:
        store.finish_run(run_id, stats)

    log.info(
        "cycle_done",
        total=stats.total,
        full=stats.ingested_full,
        incremental=stats.ingested_incremental,
        no_changes=stats.no_changes,
        skipped=stats.skipped,
        errors=stats.errors,
        submitted=stats.submitted,
        prompt_tokens=stats.prompt_tokens,
        completion_tokens=stats.completion_tokens,
        cost_usd=round(stats.cost_usd, 6),
        seconds=round(time.monotonic() - started, 2),
    )
    return stats


async def _run_cycle_guarded(settings: Settings, runtime: Runtime, stop: asyncio.Event) -> None:
    task = asyncio.create_task(
        run_cycle(
            settings,
            gitlab=runtime.gitlab,
            ov=runtime.ov,
            store=runtime.store,
            pipeline=runtime.pipeline,
            batch=runtime.batch,
            gate=runtime.gate,
            stop=stop,
        )
    )
    waiter = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            log.info("shutdown_waiting_for_inflight", grace_seconds=SHUTDOWN_GRACE_SECONDS)
            await asyncio.wait({task}, timeout=SHUTDOWN_GRACE_SECONDS)
            if not task.done():
                log.warning("shutdown_grace_expired", action="cancel")
                task.cancel()
                await asyncio.wait({task})
        if not task.cancelled() and task.exception() is not None:
            log.error("cycle_failed", error=str(task.exception()), exc_info=task.exception())
    finally:
        waiter.cancel()


async def _wait(stop: asyncio.Event, seconds: float) -> bool:
    """Return True when the full delay elapsed, False when stop was requested."""
    if seconds <= 0:
        return not stop.is_set()
    try:
        await asyncio.wait_for(stop.wait(), seconds)
    except TimeoutError:
        return True
    return False


async def _beat(path: Path) -> None:
    while True:
        touch_heartbeat(path)
        await asyncio.sleep(HEARTBEAT_PERIOD_SECONDS)


async def _poll_batches(settings: Settings, runtime: Runtime, stop: asyncio.Event) -> None:
    period = settings.llm.batch.poll_interval.total_seconds()
    while True:
        try:
            await collect_batches(
                settings,
                pipeline=runtime.pipeline,
                store=runtime.store,
                batch=runtime.batch,
                gate=runtime.gate,
            )
        except Exception as exc:
            log.error("batch_collect_failed", error=str(exc), exc_info=True)
        if not await _wait(stop, period):
            return


async def run_forever(settings: Settings, stop_event: asyncio.Event) -> None:
    async with open_runtime(settings) as runtime:
        beat_path = heartbeat_path(settings.state.data_dir)
        touch_heartbeat(beat_path)
        beat = asyncio.create_task(_beat(beat_path))
        poll: asyncio.Task[None] | None = None
        if settings.llm.mode == "batch":
            poll = asyncio.create_task(_poll_batches(settings, runtime, stop_event))
        loop = asyncio.get_running_loop()
        interval = settings.schedule.interval.total_seconds()
        next_start = loop.time() if settings.schedule.run_on_start else loop.time() + interval
        try:
            while not stop_event.is_set():
                if not await _wait(stop_event, next_start - loop.time()):
                    break
                cycle_start = loop.time()
                await _run_cycle_guarded(settings, runtime, stop_event)
                touch_heartbeat(beat_path)
                next_start = cycle_start + interval
        finally:
            beat.cancel()
            tasks = [beat] + ([poll] if poll is not None else [])
            for task in tasks:
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*tasks)
        log.info("scheduler_stopped")
