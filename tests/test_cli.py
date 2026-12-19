import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from vyasa import cli
from vyasa.health import heartbeat_path, touch_heartbeat
from vyasa.models import Repo, RepoState
from vyasa.processor.sections import SECTIONS
from vyasa.state import PendingJob, RunStats, StateStore


def write_config(path: Path, data_dir: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"state:\n  data_dir: {data_dir}\n", encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("VYASA_CONFIG", "GITLAB_TOKEN", "LLM_API_KEY", "OPENVIKING_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_missing_explicit_config_exits_with_config_error(tmp_path: Path, capsys: Any) -> None:
    code = cli.main(["--config", str(tmp_path / "absent.yaml"), "healthcheck"])

    assert code == cli.EXIT_CONFIG
    assert "config file not found" in capsys.readouterr().err


def test_config_flag_takes_precedence_over_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_data = tmp_path / "env-data"
    flag_data = tmp_path / "flag-data"
    touch_heartbeat(heartbeat_path(env_data))
    monkeypatch.setenv("VYASA_CONFIG", str(write_config(tmp_path / "env.yaml", env_data)))
    flag_config = write_config(tmp_path / "flag.yaml", flag_data)

    assert cli.main(["--config", str(flag_config), "healthcheck"]) == cli.EXIT_FAILED


def test_env_config_is_used_without_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    touch_heartbeat(heartbeat_path(data))
    monkeypatch.setenv("VYASA_CONFIG", str(write_config(tmp_path / "env.yaml", data)))

    assert cli.main(["healthcheck"]) == cli.EXIT_OK


def test_healthcheck_fails_without_heartbeat(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path / "config.yaml", tmp_path / "data")

    code = cli.main(["--config", str(config), "healthcheck"])

    assert code == cli.EXIT_FAILED
    assert "heartbeat missing" in capsys.readouterr().err


def test_healthcheck_passes_with_fresh_heartbeat(tmp_path: Path) -> None:
    data = tmp_path / "data"
    touch_heartbeat(heartbeat_path(data))
    config = write_config(tmp_path / "config.yaml", data)

    assert cli.main(["--config", str(config), "healthcheck", "--max-age", "60"]) == cli.EXIT_OK


def test_healthcheck_fails_with_stale_heartbeat(tmp_path: Path, capsys: Any) -> None:
    data = tmp_path / "data"
    beat = heartbeat_path(data)
    touch_heartbeat(beat)
    old = time.time() - 1000
    os.utime(beat, (old, old))
    config = write_config(tmp_path / "config.yaml", data)

    code = cli.main(["--config", str(config), "healthcheck", "--max-age", "300"])

    assert code == cli.EXIT_FAILED
    assert "stale" in capsys.readouterr().err


def test_status_on_empty_state(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path / "config.yaml", tmp_path / "data")

    code = cli.main(["--config", str(config), "status"])

    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    assert "Recent runs:" in out
    assert "none" in out
    assert "Tracked repositories: 0" in out


def test_status_reports_runs_and_errors(tmp_path: Path, capsys: Any) -> None:
    data = tmp_path / "data"
    store = StateStore(data / "vyasa.db")
    run_id = store.start_run()
    store.finish_run(run_id, RunStats(total=2, ingested_full=1, errors=1))
    store.save(
        RepoState(
            project_id=3,
            path_with_namespace="grp/broken",
            last_sha="abc",
            skill_hash=None,
            model_hash=None,
            sections={},
            last_full_at=None,
            incremental_count=0,
            last_ingested_at=None,
            last_status="error",
            last_error="LLMError: boom",
            ov_uri=None,
        )
    )
    store.close()
    config = write_config(tmp_path / "config.yaml", data)

    assert cli.main(["--config", str(config), "status"]) == cli.EXIT_OK

    out = capsys.readouterr().out
    assert "total=2 full=1" in out
    assert "error: grp/broken: LLMError: boom" in out


def test_render_skill_prints_full_prompt(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path / "config.yaml", tmp_path / "data")

    code = cli.main(["--config", str(config), "render-skill"])

    out = capsys.readouterr().out
    assert code == cli.EXIT_OK
    for section in SECTIONS:
        assert section.title in out


def test_render_skill_update_mode(tmp_path: Path, capsys: Any) -> None:
    config = write_config(tmp_path / "config.yaml", tmp_path / "data")

    assert cli.main(["--config", str(config), "render-skill", "--mode", "update"]) == cli.EXIT_OK
    assert capsys.readouterr().out.strip()


def test_run_once_exits_nonzero_on_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = write_config(tmp_path / "config.yaml", tmp_path / "data")

    async def ok(settings: Any) -> RunStats:
        return RunStats(total=1, ingested_full=1)

    async def failed(settings: Any) -> RunStats:
        return RunStats(total=1, errors=1)

    monkeypatch.setattr(cli, "_run_once", ok)
    assert cli.main(["--config", str(config), "run", "--once"]) == cli.EXIT_OK

    monkeypatch.setattr(cli, "_run_once", failed)
    assert cli.main(["--config", str(config), "run", "--once"]) == cli.EXIT_FAILED


def test_default_command_is_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = write_config(tmp_path / "config.yaml", tmp_path / "data")
    calls: list[str] = []

    async def fake_serve(settings: Any) -> None:
        calls.append("serve")

    monkeypatch.setattr(cli, "_serve", fake_serve)

    assert cli.main(["--config", str(config)]) == cli.EXIT_OK
    assert calls == ["serve"]


def test_check_reports_missing_secrets(tmp_path: Path, capsys: Any) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        f"state:\n  data_dir: {tmp_path / 'data'}\nopenviking:\n  url: http://127.0.0.1:9\n",
        encoding="utf-8",
    )

    code = cli.main(["--config", str(config), "check"])

    out = capsys.readouterr().out
    assert code == cli.EXIT_FAILED
    assert "[ok] skill" in out
    assert "[FAIL] llm key" in out
    assert "[FAIL] gitlab token" in out
    assert "[FAIL] openviking" in out


def test_status_lists_pending_batch_jobs(tmp_path: Path, capsys: Any) -> None:
    data = tmp_path / "data"
    store = StateStore(data / "vyasa.db")
    repo = Repo(
        project_id=3,
        path_with_namespace="grp/queued",
        name="queued",
        default_branch="main",
        http_url_to_repo="https://gl.example.com/grp/queued.git",
        web_url="https://gl.example.com/grp/queued",
    )
    submitted_at = (datetime.now(UTC) - timedelta(minutes=42)).isoformat()
    store.save_pending(
        PendingJob(
            project_id=3,
            batch_id="batch-9",
            custom_id="3:abcdef1234567890",
            mode="full",
            sha="abcdef1234567890",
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
    store.close()
    config = write_config(tmp_path / "config.yaml", data)

    assert cli.main(["--config", str(config), "status"]) == cli.EXIT_OK

    out = capsys.readouterr().out
    assert "Pending batch jobs: 1" in out
    assert "grp/queued batch=batch-9 mode=full sha=abcdef123456 age=42m" in out


def test_check_reports_batch_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        f"state:\n  data_dir: {tmp_path / 'data'}\n"
        "llm:\n  mode: batch\n  reasoning_style: openrouter\n"
        "  batch:\n    min_requests: 3\n    provider_only: [Anthropic]\n",
        encoding="utf-8",
    )

    async def ok_gitlab(settings: Any) -> tuple[bool, str]:
        return True, "stub"

    async def ok_openviking(settings: Any) -> tuple[bool, str]:
        return True, "stub"

    monkeypatch.setattr(cli, "_check_gitlab", ok_gitlab)
    monkeypatch.setattr(cli, "_check_openviking", ok_openviking)

    cli.main(["--config", str(config), "check"])

    out = capsys.readouterr().out
    assert "[ok] llm batch: min_requests=3" in out
    assert "provider_only=Anthropic" in out
    assert "[ok] gitlab: stub" in out


def test_check_reports_sync_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    config = write_config(tmp_path / "config.yaml", tmp_path / "data")

    async def ok(settings: Any) -> tuple[bool, str]:
        return True, "stub"

    monkeypatch.setattr(cli, "_check_gitlab", ok)
    monkeypatch.setattr(cli, "_check_openviking", ok)

    cli.main(["--config", str(config), "check"])

    assert "[ok] llm mode: sync" in capsys.readouterr().out


def _tracked(store: StateStore, project_id: int, path: str) -> None:
    store.save(
        RepoState(
            project_id=project_id,
            path_with_namespace=path,
            last_sha="abc",
            skill_hash=None,
            model_hash=None,
            sections={},
            last_full_at=None,
            incremental_count=0,
            last_ingested_at=None,
            last_status="ok",
            last_error=None,
            ov_uri=None,
        )
    )


def test_refresh_marks_selected_repos(tmp_path: Path, capsys: Any) -> None:
    data = tmp_path / "data"
    store = StateStore(data / "vyasa.db")
    _tracked(store, 1, "grp/sub/a")
    _tracked(store, 2, "grp/sub/b")
    _tracked(store, 3, "other/c")
    _tracked(store, 4, "grp/subway")
    store.close()
    config = write_config(tmp_path / "config.yaml", data)

    assert cli.main(["--config", str(config), "refresh", "grp/sub", "3"]) == cli.EXIT_OK
    assert "requested for 3 repositories" in capsys.readouterr().out

    store = StateStore(data / "vyasa.db")
    flagged = {s.project_id for s in store.all() if s.refresh_requested}
    store.close()
    assert flagged == {1, 2, 3}

    assert cli.main(["--config", str(config), "status"]) == cli.EXIT_OK
    assert "Full refresh requested: 3" in capsys.readouterr().out


def test_refresh_all_and_unknown(tmp_path: Path, capsys: Any) -> None:
    data = tmp_path / "data"
    store = StateStore(data / "vyasa.db")
    _tracked(store, 1, "grp/a")
    _tracked(store, 2, "grp/b")
    store.close()
    config = write_config(tmp_path / "config.yaml", data)

    assert cli.main(["--config", str(config), "refresh", "nope/x"]) == cli.EXIT_FAILED
    assert "not tracked: nope/x" in capsys.readouterr().err
    assert cli.main(["--config", str(config), "refresh", "--all"]) == cli.EXIT_OK
    assert "requested for 2 repositories" in capsys.readouterr().out
