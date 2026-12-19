import sqlite3
import threading
from pathlib import Path

import pytest

from vyasa.models import Repo, RepoState
from vyasa.state import _MIGRATIONS, PendingJob, RunStats, StateStore


def make_state(project_id: int, **overrides: object) -> RepoState:
    values: dict[str, object] = {
        "project_id": project_id,
        "path_with_namespace": f"team/repo-{project_id}",
        "last_sha": "abc123",
        "skill_hash": "skill",
        "model_hash": "model",
        "sections": {"overview": "Hello", "architecture": "Layers: a -> b"},
        "last_full_at": "2026-01-01T00:00:00+00:00",
        "incremental_count": 2,
        "last_ingested_at": "2026-01-02T00:00:00+00:00",
        "last_status": "ok",
        "last_error": None,
        "ov_uri": "viking://resources/repos/team/repo",
        "total_prompt_tokens": 10,
        "total_completion_tokens": 5,
        "total_cost_usd": 0.25,
    }
    values.update(overrides)
    return RepoState(**values)  # type: ignore[arg-type]


@pytest.fixture
def store(tmp_path: Path) -> StateStore:
    s = StateStore(tmp_path / "data" / "vyasa.db")
    yield s
    s.close()


def test_creates_parent_dirs_and_wal_mode(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "dir" / "vyasa.db"
    s = StateStore(db)
    try:
        assert db.is_file()
        assert s._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert s._conn.execute("PRAGMA user_version").fetchone()[0] == 3
    finally:
        s.close()


def test_roundtrip_with_sections_json(store: StateStore) -> None:
    state = make_state(1)
    store.save(state)

    loaded = store.get(1)
    assert loaded == state
    assert list(loaded.sections) == ["overview", "architecture"]


def test_get_missing_returns_none(store: StateStore) -> None:
    assert store.get(404) is None


def test_save_upserts(store: StateStore) -> None:
    store.save(make_state(1))
    store.save(make_state(1, last_sha="def456", sections={}, last_error="boom"))

    loaded = store.get(1)
    assert loaded is not None
    assert loaded.last_sha == "def456"
    assert loaded.sections == {}
    assert loaded.last_error == "boom"
    assert len(store.all()) == 1


def test_all_ordered_and_delete(store: StateStore) -> None:
    store.save(make_state(3))
    store.save(make_state(1))
    store.save(make_state(2))

    assert [s.project_id for s in store.all()] == [1, 2, 3]

    store.delete(2)
    assert store.get(2) is None
    assert [s.project_id for s in store.all()] == [1, 3]
    store.delete(999)


def test_runs_lifecycle(store: StateStore) -> None:
    first = store.start_run()
    second = store.start_run()
    assert second > first

    store.finish_run(
        first,
        RunStats(
            total=5,
            ingested_full=2,
            ingested_incremental=1,
            no_changes=1,
            skipped=0,
            errors=1,
            prompt_tokens=100,
            completion_tokens=50,
            cost_usd=0.5,
        ),
    )

    runs = store.last_runs(limit=10)
    assert [r["id"] for r in runs] == [second, first]
    finished = runs[1]
    assert finished["total"] == 5
    assert finished["ingested_full"] == 2
    assert finished["ingested_incremental"] == 1
    assert finished["no_changes"] == 1
    assert finished["errors"] == 1
    assert finished["prompt_tokens"] == 100
    assert finished["completion_tokens"] == 50
    assert finished["cost_usd"] == 0.5
    assert finished["started_at"]
    assert finished["finished_at"]
    assert runs[0]["finished_at"] is None


def test_last_runs_respects_limit(store: StateStore) -> None:
    for _ in range(3):
        store.start_run()
    assert len(store.last_runs(limit=2)) == 2
    assert store.last_runs(limit=0) == []


def test_finish_unknown_run_raises(store: StateStore) -> None:
    with pytest.raises(ValueError):
        store.finish_run(12345, RunStats())


def test_reopen_persists_and_does_not_remigrate(tmp_path: Path) -> None:
    db = tmp_path / "vyasa.db"
    first = StateStore(db)
    first.save(make_state(7))
    run_id = first.start_run()
    first.close()

    second = StateStore(db)
    try:
        loaded = second.get(7)
        assert loaded is not None
        assert loaded.sections["overview"] == "Hello"
        assert second.last_runs()[0]["id"] == run_id
        assert second._conn.execute("PRAGMA user_version").fetchone()[0] == 3
    finally:
        second.close()


def test_schema_matches_repo_state_fields(store: StateStore) -> None:
    columns = {row[1] for row in store._conn.execute("PRAGMA table_info(repo_state)")}
    expected = set(RepoState.__dataclass_fields__)
    assert columns == expected


def test_concurrent_saves_from_threads(store: StateStore) -> None:
    per_thread = 25
    thread_count = 8
    errors: list[BaseException] = []

    def worker(offset: int) -> None:
        try:
            for i in range(per_thread):
                project_id = offset * per_thread + i
                store.save(make_state(project_id))
                store.save(make_state(project_id, last_status="done"))
                store.get(project_id)
            store.save(make_state(10_000, last_sha=f"thread-{offset}"))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(thread_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    states = store.all()
    assert len(states) == per_thread * thread_count + 1
    assert all(s.last_status == "done" for s in states if s.project_id < 10_000)
    assert store.get(10_000).last_sha.startswith("thread-")  # type: ignore[union-attr]


def test_closed_store_rejects_use(tmp_path: Path) -> None:
    s = StateStore(tmp_path / "vyasa.db")
    s.close()
    with pytest.raises(sqlite3.ProgrammingError):
        s.get(1)


def make_pending(project_id: int, **overrides: object) -> PendingJob:
    values: dict[str, object] = {
        "project_id": project_id,
        "batch_id": "batch-1",
        "custom_id": f"{project_id}:abc123",
        "mode": "full",
        "sha": "abc123",
        "from_sha": None,
        "repo": Repo(
            project_id=project_id,
            path_with_namespace=f"team/repo-{project_id}",
            name=f"repo-{project_id}",
            default_branch="main",
            http_url_to_repo="https://gitlab.test/team/repo.git",
            web_url="https://gitlab.test/team/repo",
        ),
        "request_body": {"model": "m", "messages": []},
        "previous_sections": {"overview": "Hi"},
        "languages": {"Python": 90.0},
        "skill_hash": "skill",
        "model_hash": "model",
        "submitted_at": "2026-01-01T00:00:00+00:00",
    }
    values.update(overrides)
    return PendingJob(**values)  # type: ignore[arg-type]


def test_v1_database_upgrades_and_keeps_data(tmp_path: Path) -> None:
    db = tmp_path / "vyasa.db"
    raw = sqlite3.connect(db)
    raw.executescript(_MIGRATIONS[0])
    raw.execute("PRAGMA user_version = 1")
    raw.execute(
        "INSERT INTO repo_state (project_id, path_with_namespace, sections) VALUES (?, ?, ?)",
        (7, "team/old", "{}"),
    )
    raw.commit()
    raw.close()

    s = StateStore(db)
    try:
        assert s._conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert s.get(7) is not None
        assert s.pending_batches() == []
        run_id = s.start_run()
        s.finish_run(run_id, RunStats(submitted=3))
        assert s.last_runs()[0]["submitted"] == 3
    finally:
        s.close()


def test_pending_job_roundtrip_and_delete(store: StateStore) -> None:
    job = make_pending(1)
    store.save_pending(job)

    assert store.get_pending(1) == job
    assert store.pending_batches() == [job]

    store.save_pending(make_pending(2, submitted_at="2025-12-31T00:00:00+00:00"))
    assert [j.project_id for j in store.pending_batches()] == [2, 1]

    store.delete_pending(1)
    assert store.get_pending(1) is None
    assert [j.project_id for j in store.pending_batches()] == [2]


def test_pending_custom_id_is_unique(store: StateStore) -> None:
    store.save_pending(make_pending(1))
    with pytest.raises(sqlite3.IntegrityError):
        store.save_pending(make_pending(2, custom_id="1:abc123"))


def test_refresh_request_survives_save_and_clears(store: StateStore) -> None:
    store.save(make_state(1))
    store.save(make_state(2))

    assert store.request_refresh([1]) == 1
    store.save(make_state(1, last_sha="def456"))
    assert store.get(1).refresh_requested is True
    assert store.get(2).refresh_requested is False

    store.clear_refresh(1)
    assert store.get(1).refresh_requested is False
    assert store.request_refresh() == 2
    assert all(s.refresh_requested for s in store.all())
