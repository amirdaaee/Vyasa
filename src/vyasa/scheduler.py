import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from vyasa.config import Settings
from vyasa.errors import VyasaError
from vyasa.health import heartbeat_path, touch_heartbeat
from vyasa.llm import LLMClient, load_skill
from vyasa.log import get_logger
from vyasa.memory import OpenVikingClient
from vyasa.models import Repo
from vyasa.pipeline import Outcome, Pipeline, RepoResult
from vyasa.repos import GitLabClient, IgnoreMatcher, remove_tree
from vyasa.state import RunStats, StateStore

SHUTDOWN_GRACE_SECONDS = 300.0
HEARTBEAT_PERIOD_SECONDS = 60.0

log = get_logger(__name__)


@dataclass(slots=True)
class Runtime:
    gitlab: GitLabClient
    llm: LLMClient
    ov: OpenVikingClient
    store: StateStore
    pipeline: Pipeline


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
            OpenVikingClient(settings.openviking) as ov,
        ):
            pipeline = Pipeline(settings, gitlab, llm, ov, store, skill, ignore)
            yield Runtime(gitlab=gitlab, llm=llm, ov=ov, store=store, pipeline=pipeline)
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


async def run_cycle(
    settings: Settings,
    *,
    gitlab: GitLabClient,
    ov: OpenVikingClient,
    store: StateStore,
    pipeline: Pipeline,
    stop: asyncio.Event | None = None,
) -> RunStats:
    stats = RunStats()
    started = time.monotonic()
    run_id = store.start_run()
    try:
        repos = await gitlab.discover()
        stats.total = len(repos)
        semaphore = asyncio.Semaphore(settings.schedule.concurrency)

        async def run_one(repo: Repo) -> None:
            if stop is not None and stop.is_set():
                stats.skipped += 1
                return
            async with semaphore:
                if stop is not None and stop.is_set():
                    stats.skipped += 1
                    return
                _tally(stats, await pipeline.process_repo(repo))

        async with asyncio.TaskGroup() as group:
            for repo in repos:
                group.create_task(run_one(repo))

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


async def run_forever(settings: Settings, stop_event: asyncio.Event) -> None:
    async with open_runtime(settings) as runtime:
        beat_path = heartbeat_path(settings.state.data_dir)
        touch_heartbeat(beat_path)
        beat = asyncio.create_task(_beat(beat_path))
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
            with contextlib.suppress(asyncio.CancelledError):
                await beat
        log.info("scheduler_stopped")
