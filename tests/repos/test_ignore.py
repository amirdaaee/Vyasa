import os
import subprocess
from pathlib import Path

from vyasa.repos.ignore import IgnoreMatcher


def test_bare_name_matches_at_any_depth_as_dir_or_file() -> None:
    matcher = IgnoreMatcher(["node_modules"])
    assert matcher.matches("node_modules/pkg/index.js")
    assert matcher.matches("packages/web/node_modules/pkg/index.js")
    assert matcher.matches("packages/web/node_modules", is_dir=True)
    assert matcher.matches("tools/node_modules")
    assert not matcher.matches("src/modules/index.js")


def test_glob_matches_anywhere() -> None:
    matcher = IgnoreMatcher(["*.lock"])
    assert matcher.matches("yarn.lock")
    assert matcher.matches("services/api/Cargo.lock")
    assert not matcher.matches("lock.py")
    assert not matcher.matches("yarn.lock.bak")


def test_directory_only_pattern_ignores_files_named_like_it() -> None:
    matcher = IgnoreMatcher(["build/"])
    assert not matcher.matches("build")
    assert matcher.matches("build", is_dir=True)
    assert matcher.matches("app/build", is_dir=True)
    assert matcher.matches("build/out.js")


def test_parent_directory_match_covers_children() -> None:
    matcher = IgnoreMatcher(["vendor"])
    assert matcher.matches("vendor/github.com/x/y.go")
    assert not matcher.matches("src/vendorish.go")


def test_negation_reincludes_file() -> None:
    matcher = IgnoreMatcher(["*.log", "!keep.log"])
    assert matcher.matches("a/debug.log")
    assert not matcher.matches("keep.log")


def test_blank_and_comment_lines_are_ignored() -> None:
    matcher = IgnoreMatcher(["", "# comment", "dist"])
    assert matcher.matches("dist/bundle.js")
    assert matcher.sparse_checkout_lines() == ["/*", "!dist"]


def test_sparse_checkout_lines() -> None:
    matcher = IgnoreMatcher(["node_modules", "*.lock", "!keep.lock", ".git", "dist/"])
    assert matcher.sparse_checkout_lines() == [
        "/*",
        "!node_modules",
        "!*.lock",
        "keep.lock",
        "!dist/",
    ]


def _git(cwd: Path, *args: str, input: str | None = None) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    result = subprocess.run(
        ["git", *args], cwd=cwd, input=input, capture_output=True, text=True, check=True, env=env
    )
    return result.stdout


def test_sparse_checkout_with_real_git_excludes_ignored(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    files = [
        "node_modules/pkg/index.js",
        "src/node_modules/inner/a.js",
        "src/main.py",
        "src/deep/x.lock",
        "yarn.lock",
        "README.md",
    ]
    for rel in files:
        target = origin / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("content\n", encoding="utf-8")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-q", "-m", "init")

    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--no-checkout", origin.as_uri(), str(clone))
    matcher = IgnoreMatcher(["node_modules", "*.lock"])
    _git(
        clone,
        "sparse-checkout",
        "set",
        "--no-cone",
        "--stdin",
        input="\n".join(matcher.sparse_checkout_lines()) + "\n",
    )
    _git(clone, "checkout", "-q", "main")

    assert not (clone / "node_modules").exists()
    assert not (clone / "src" / "node_modules").exists()
    assert not (clone / "src" / "deep" / "x.lock").exists()
    assert not (clone / "yarn.lock").exists()
    assert (clone / "src" / "main.py").is_file()
    assert (clone / "README.md").is_file()
