import os
import subprocess
from pathlib import Path

import pytest

from vyasa.config import GitLabSettings
from vyasa.errors import GitError
from vyasa.models import Repo
from vyasa.repos.ignore import IgnoreMatcher
from vyasa.repos.ops import clone_repo, remove_tree

TOKEN = "tok-s3cret-value"


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, env=env
    )
    return result.stdout.strip()


@pytest.fixture
def upstream(tmp_path: Path) -> tuple[Path, str]:
    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    for rel, text in {
        "src/main.py": "print('hi')\n",
        "node_modules/pkg/index.js": "module.exports = 1\n",
        "README.md": "# app\n",
    }.items():
        target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", "init")
    head = _git(work, "rev-parse", "HEAD")

    bare = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare))
    _git(bare, "config", "uploadpack.allowFilter", "true")
    _git(bare, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(work, "push", "-q", str(bare), "main")
    return bare, head


def make_repo(bare: Path, default_branch: str | None = "main") -> Repo:
    return Repo(
        project_id=1,
        path_with_namespace="grp/app",
        name="app",
        default_branch=default_branch,
        http_url_to_repo=bare.as_uri(),
        web_url="https://gl.example.com/grp/app",
    )


def make_settings(monkeypatch: pytest.MonkeyPatch) -> GitLabSettings:
    monkeypatch.setenv("GITLAB_TOKEN", TOKEN)
    return GitLabSettings()


async def test_clone_checks_out_sha_and_skips_ignored(
    upstream: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare, head = upstream
    dest = tmp_path / "dest"
    sha = await clone_repo(
        make_repo(bare),
        dest,
        make_settings(monkeypatch),
        IgnoreMatcher(["node_modules"]),
        sha=head,
    )
    assert sha == head
    assert (dest / "src" / "main.py").is_file()
    assert (dest / "README.md").is_file()
    assert not (dest / "node_modules").exists()


async def test_clone_defaults_to_default_branch(
    upstream: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare, head = upstream
    sha = await clone_repo(
        make_repo(bare), tmp_path / "dest", make_settings(monkeypatch), IgnoreMatcher([])
    )
    assert sha == head


async def test_unknown_sha_falls_back_to_default_branch(
    upstream: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare, head = upstream
    sha = await clone_repo(
        make_repo(bare),
        tmp_path / "dest",
        make_settings(monkeypatch),
        IgnoreMatcher([]),
        sha="0" * 40,
    )
    assert sha == head


async def test_failure_raises_and_cleans_dest(
    upstream: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare, _ = upstream
    dest = tmp_path / "dest"
    with pytest.raises(GitError):
        await clone_repo(
            make_repo(bare, default_branch="does-not-exist"),
            dest,
            make_settings(monkeypatch),
            IgnoreMatcher([]),
        )
    assert not dest.exists()


async def test_error_message_is_redacted(
    upstream: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare, _ = upstream
    bad = make_repo(bare, default_branch="missing")
    bad.http_url_to_repo = f"{bare.as_uri()}-{TOKEN}"
    with pytest.raises(GitError) as info:
        await clone_repo(bad, tmp_path / "dest", make_settings(monkeypatch), IgnoreMatcher([]))
    assert TOKEN not in str(info.value)
    assert "***" in str(info.value)


async def test_non_empty_dest_is_left_untouched(
    upstream: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare, _ = upstream
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(GitError):
        await clone_repo(make_repo(bare), dest, make_settings(monkeypatch), IgnoreMatcher([]))
    assert (dest / "keep.txt").read_text(encoding="utf-8") == "mine"


def test_remove_tree_handles_read_only_files_and_missing(tmp_path: Path) -> None:
    target = tmp_path / "tree"
    (target / "objects").mkdir(parents=True)
    packed = target / "objects" / "pack.idx"
    packed.write_text("x", encoding="utf-8")
    packed.chmod(0o444)
    remove_tree(target)
    assert not target.exists()
    remove_tree(target)


async def test_checkout_sends_auth_for_lazy_blob_fetch(
    upstream: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vyasa.repos import ops

    calls: list[tuple[list[str], dict[str, str] | None]] = []
    real = ops.run_git

    async def spy(args: list[str], **kwargs: object) -> str:
        calls.append((args, kwargs.get("env")))  # type: ignore[arg-type]
        return await real(args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ops, "run_git", spy)
    bare, _ = upstream
    await clone_repo(
        make_repo(bare), tmp_path / "dest", make_settings(monkeypatch), IgnoreMatcher([])
    )

    needs_auth = [env for args, env in calls if args[0] in {"fetch", "sparse-checkout", "checkout"}]
    assert len(needs_auth) == 3
    assert all(env and "Authorization" in env["GIT_CONFIG_VALUE_0"] for env in needs_auth)
