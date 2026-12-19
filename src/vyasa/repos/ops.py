import asyncio
import base64
import contextlib
import os
import shutil
import stat
from pathlib import Path

from vyasa.config import GitLabSettings
from vyasa.errors import GitError
from vyasa.log import get_logger
from vyasa.models import Repo
from vyasa.repos.ignore import IgnoreMatcher

GIT_TIMEOUT = 600.0

log = get_logger(__name__)


async def run_git(
    args: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
    input: str | None = None,
    timeout: float = GIT_TIMEOUT,
    secrets: tuple[str, ...] = (),
) -> str:
    subcommand = args[0] if args else ""
    process_env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        **(env or {}),
    }
    try:
        proc = await asyncio.create_subprocess_exec(
            "git",
            *args,
            cwd=cwd,
            env=process_env,
            stdin=asyncio.subprocess.PIPE if input is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise GitError(f"could not run git {subcommand}: {exc}") from exc

    data = input.encode() if input is not None else None
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(data), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise GitError(f"git {subcommand} timed out after {timeout:.0f}s") from None

    if proc.returncode != 0:
        message = _redact(stderr.decode(errors="replace").strip(), secrets)
        raise GitError(f"git {subcommand} failed with exit code {proc.returncode}: {message}")
    return stdout.decode(errors="replace")


async def clone_repo(
    repo: Repo,
    dest: Path,
    settings: GitLabSettings,
    ignore: IgnoreMatcher,
    sha: str | None = None,
) -> str:
    token = settings.token()
    if repo.default_branch is None and sha is None:
        raise GitError(f"{repo.path_with_namespace} has no default branch and no sha was given")
    if dest.exists() and any(dest.iterdir()):
        raise GitError(f"clone destination is not empty: {dest}")

    dest.mkdir(parents=True, exist_ok=True)
    try:
        return await _clone(repo, dest, settings, ignore, sha, token)
    except BaseException:
        remove_tree(dest)
        raise


async def _clone(
    repo: Repo,
    dest: Path,
    settings: GitLabSettings,
    ignore: IgnoreMatcher,
    sha: str | None,
    token: str,
) -> str:
    basic = base64.b64encode(f"oauth2:{token}".encode()).decode()
    secrets = (token, basic)
    auth_env = {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.extraHeader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}",
    }

    async def git(
        args: list[str], env: dict[str, str] | None = None, input: str | None = None
    ) -> str:
        return await run_git(args, cwd=dest, env=env, input=input, secrets=secrets)

    fetch = [
        "fetch",
        "--depth",
        str(settings.clone_depth),
        f"--filter=blob:limit={settings.max_blob_size}",
        "--no-tags",
        "origin",
    ]
    await git(["init", "-q"])
    await git(["remote", "add", "origin", repo.http_url_to_repo])
    try:
        await git([*fetch, sha or repo.default_branch or ""], env=auth_env)
    except GitError as exc:
        if sha is None or repo.default_branch is None:
            raise
        log.warning(
            "fetch by sha rejected, falling back to default branch",
            project=repo.path_with_namespace,
            sha=sha[:12],
            error=str(exc),
        )
        await git([*fetch, repo.default_branch], env=auth_env)

    fetched = (await git(["rev-parse", "FETCH_HEAD"])).strip()
    if sha is not None and fetched != sha:
        log.warning(
            "checked out commit differs from requested sha",
            project=repo.path_with_namespace,
            requested=sha[:12],
            fetched=fetched[:12],
        )

    lines = "\n".join(ignore.sparse_checkout_lines()) + "\n"
    # Partial clone: checkout lazily fetches filtered blobs, so it needs auth too.
    await git(["sparse-checkout", "set", "--no-cone", "--stdin"], env=auth_env, input=lines)
    await git(["checkout", "-q", "--detach", "FETCH_HEAD"], env=auth_env)
    return (await git(["rev-parse", "HEAD"])).strip()


def remove_tree(path: Path) -> None:
    if not os.path.lexists(path):
        return
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
        return
    shutil.rmtree(path, onexc=_make_removable_and_retry)


def _make_removable_and_retry(func, failed: str, exc: BaseException) -> None:
    if not isinstance(exc, PermissionError):
        raise exc
    for target in (os.path.dirname(failed), failed):
        with contextlib.suppress(OSError):
            os.chmod(target, stat.S_IRWXU)
    func(failed)


def _redact(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text
