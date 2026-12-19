import argparse
import asyncio
import signal
import sys
import time
from collections import Counter
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from typing import Any

from vyasa.config import Settings
from vyasa.errors import ConfigError, VyasaError
from vyasa.health import heartbeat_age, heartbeat_path
from vyasa.llm import full_system_prompt, load_skill, update_system_prompt
from vyasa.log import setup_logging
from vyasa.memory import OpenVikingClient
from vyasa.repos import GitLabClient
from vyasa.scheduler import open_runtime, run_cycle, run_forever
from vyasa.state import RunStats, StateStore

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIG = 2
DEFAULT_MAX_AGE_SECONDS = 300.0
RECENT_RUNS = 5
MAX_ERROR_PREVIEW = 200


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vyasa",
        description="Summarize GitLab repositories into OpenViking knowledge base entries.",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="config file (default: $VYASA_CONFIG or /config/config.yaml)",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = commands.add_parser("run", help="run the scheduler (default)")
    run.add_argument("--once", action="store_true", help="run a single cycle and exit")

    commands.add_parser("status", help="show recent runs and tracked repositories")
    commands.add_parser("check", help="validate configuration and reach external services")

    refresh = commands.add_parser(
        "refresh", help="force a full refresh of repositories on the next cycle"
    )
    target = refresh.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", action="store_true", help="every tracked repository")
    target.add_argument(
        "repos",
        nargs="*",
        default=[],
        metavar="REPO",
        help="repository path (group/repo), group path (all repos below it) or project id",
    )

    health = commands.add_parser("healthcheck", help="exit 0 when the heartbeat is fresh")
    health.add_argument(
        "--max-age",
        type=float,
        default=DEFAULT_MAX_AGE_SECONDS,
        metavar="SECONDS",
        help="maximum heartbeat age in seconds (default: %(default)s)",
    )

    render = commands.add_parser("render-skill", help="print the effective system prompt")
    render.add_argument("--mode", choices=["full", "update"], default="full")
    return parser


async def _serve(settings: Settings) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    await run_forever(settings, stop)


async def _run_once(settings: Settings) -> RunStats:
    async with open_runtime(settings) as runtime:
        return await run_cycle(
            settings,
            gitlab=runtime.gitlab,
            ov=runtime.ov,
            store=runtime.store,
            pipeline=runtime.pipeline,
        )


def _cmd_run(settings: Settings, once: bool) -> int:
    setup_logging(settings.logging)
    if once:
        stats = asyncio.run(_run_once(settings))
        return EXIT_FAILED if stats.errors else EXIT_OK
    asyncio.run(_serve(settings))
    return EXIT_OK


def _cmd_status(settings: Settings) -> int:
    store = StateStore(settings.state.db_path)
    try:
        runs = store.last_runs(RECENT_RUNS)
        states = store.all()
        pending = store.pending_batches()
    finally:
        store.close()

    print("Recent runs:")
    if not runs:
        print("  none")
    for run in runs:
        print(
            f"  #{run['id']} started={run['started_at']} "
            f"finished={run['finished_at'] or '-'} total={run['total']} "
            f"full={run['ingested_full']} incremental={run['ingested_incremental']} "
            f"no_changes={run['no_changes']} skipped={run['skipped']} errors={run['errors']}"
        )

    print(f"Tracked repositories: {len(states)}")
    counts = Counter(state.last_status or "pending" for state in states)
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")
    refresh = sum(state.refresh_requested for state in states)
    if refresh:
        print(f"Full refresh requested: {refresh}")
    print(f"Total LLM cost: ${sum(state.total_cost_usd for state in states):.4f}")

    print(f"Pending batch jobs: {len(pending)}")
    now = datetime.now(UTC)
    for job in pending:
        age = now - datetime.fromisoformat(job.submitted_at)
        print(
            f"  {job.repo.path_with_namespace} batch={job.batch_id} mode={job.mode} "
            f"sha={job.sha[:12]} age={int(age.total_seconds() // 60)}m"
        )

    for state in states:
        if state.last_status == "error":
            error = (state.last_error or "")[:MAX_ERROR_PREVIEW]
            print(f"  error: {state.path_with_namespace}: {error}")
    return EXIT_OK


def _cmd_refresh(settings: Settings, all_repos: bool, targets: list[str]) -> int:
    store = StateStore(settings.state.db_path)
    try:
        if all_repos:
            count = store.request_refresh()
            print(f"full refresh requested for {count} repositories")
            return EXIT_OK
        states = store.all()
        selected: set[int] = set()
        unknown: list[str] = []
        for target in targets:
            name = target.strip("/")
            matches = {
                s.project_id
                for s in states
                if str(s.project_id) == name
                or s.path_with_namespace == name
                or s.path_with_namespace.startswith(name + "/")
            }
            if not matches:
                unknown.append(target)
            selected |= matches
        if unknown:
            print(f"not tracked: {', '.join(unknown)}", file=sys.stderr)
            return EXIT_FAILED
        count = store.request_refresh(sorted(selected))
    finally:
        store.close()
    print(f"full refresh requested for {count} repositories")
    return EXIT_OK


def _cmd_healthcheck(settings: Settings, max_age: float) -> int:
    age = heartbeat_age(heartbeat_path(settings.state.data_dir), time.time())
    if age is None:
        print("heartbeat missing", file=sys.stderr)
        return EXIT_FAILED
    if age > max_age:
        print(f"heartbeat stale: {age:.0f}s old (max {max_age:.0f}s)", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_OK


def _cmd_render_skill(settings: Settings, mode: str) -> int:
    skill = load_skill(settings.skill.path)
    prompt = full_system_prompt(skill) if mode == "full" else update_system_prompt(skill)
    print(prompt)
    return EXIT_OK


def _report(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    return ok


async def _check_gitlab(settings: Settings) -> tuple[bool, str]:
    async with GitLabClient(settings.gitlab) as gitlab:
        user = await gitlab.current_user()
        repos = await gitlab.discover()
        complete = gitlab.last_discovery_complete
    detail = f"authenticated as {user}, {len(repos)} repos discovered"
    if not complete:
        return False, detail + " (some sources failed)"
    return True, detail


async def _check_openviking(settings: Settings) -> tuple[bool, str]:
    async with OpenVikingClient(settings.openviking) as ov:
        healthy = await ov.health()
    return healthy, settings.openviking.url if healthy else f"{settings.openviking.url} unhealthy"


def _check_step(name: str, step: Callable[[], Coroutine[Any, Any, tuple[bool, str]]]) -> bool:
    try:
        ok, detail = asyncio.run(step())
    except VyasaError as exc:
        return _report(name, False, str(exc))
    return _report(name, ok, detail)


def _cmd_check(settings: Settings) -> int:
    results: list[bool] = []
    try:
        skill = load_skill(settings.skill.path)
        results.append(_report("skill", True, f"{skill.name} ({skill.source})"))
    except VyasaError as exc:
        results.append(_report("skill", False, str(exc)))

    for name, check in (("llm key", settings.llm.api_key), ("gitlab token", settings.gitlab.token)):
        try:
            check()
            results.append(_report(name, True, "set"))
        except ConfigError as exc:
            results.append(_report(name, False, str(exc)))

    llm = settings.llm
    if llm.mode == "batch":
        cfg = llm.batch
        providers = ",".join(cfg.provider_only) or "-"
        detail = (
            f"min_requests={cfg.min_requests} poll_interval={cfg.poll_interval} "
            f"max_wait={cfg.max_wait} fallback={cfg.fallback} "
            f"max_batch_bytes={cfg.max_batch_bytes} provider_only={providers}"
        )
        results.append(_report("llm batch", True, detail))
    else:
        results.append(_report("llm mode", True, "sync"))

    results.append(_check_step("gitlab", lambda: _check_gitlab(settings)))
    results.append(_check_step("openviking", lambda: _check_openviking(settings)))
    return EXIT_OK if all(results) else EXIT_FAILED


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    command = args.command or "run"
    try:
        settings = Settings.load(args.config)
        if command == "run":
            return _cmd_run(settings, once=getattr(args, "once", False))
        if command == "status":
            return _cmd_status(settings)
        if command == "check":
            setup_logging(settings.logging)
            return _cmd_check(settings)
        if command == "refresh":
            return _cmd_refresh(settings, args.all, args.repos)
        if command == "healthcheck":
            return _cmd_healthcheck(settings, args.max_age)
        return _cmd_render_skill(settings, args.mode)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except VyasaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        return 130
