from collections import Counter
from pathlib import Path

from vyasa.models import FileEntry, Repo
from vyasa.processor.digest.classify import TIER_ORDER, is_migration
from vyasa.processor.digest.tokens import count_tokens, truncate_to_tokens

MIGRATIONS_KEEP = 5
LIST_CAP = 25
FILE_RULE = "=" * 48
MIN_PARTIAL_TOKENS = 300
BLOCK_OVERHEAD_TOKENS = 60


def tier_rank(tier: str) -> int:
    return TIER_ORDER.index(tier) if tier in TIER_ORDER else len(TIER_ORDER)


def sort_key(entry: FileEntry) -> tuple[int, int, str]:
    return (tier_rank(entry.tier), entry.path.count("/"), entry.path)


def read_text(root: Path, path: str) -> str | None:
    try:
        return (root / path).read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None


def truncate_lines(text: str, max_lines: int) -> tuple[str, bool]:
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text, False
    kept = "\n".join(lines[:max_lines])
    return f"{kept}\n... [truncated {len(lines) - max_lines} lines]", True


def prune_migrations(entries: list[FileEntry]) -> tuple[list[FileEntry], list[tuple[str, str]]]:
    migrations: dict[str, list[FileEntry]] = {}
    for entry in entries:
        if is_migration(entry.path):
            parent = entry.path.rpartition("/")[0]
            migrations.setdefault(parent, []).append(entry)
    dropped: set[str] = set()
    pruned: list[tuple[str, str]] = []
    for group in migrations.values():
        group.sort(key=lambda e: e.path)
        for entry in group[: max(len(group) - MIGRATIONS_KEEP, 0)]:
            dropped.add(entry.path)
            pruned.append((entry.path, "older migration"))
    kept = [e for e in entries if e.path not in dropped]
    return kept, pruned


def render_block(entry: FileEntry, mode: str, body: str) -> str:
    return (
        f"{FILE_RULE}\nFILE: {entry.path}  [{entry.tier}, {mode}]\n{FILE_RULE}\n{body.rstrip()}\n"
    )


def _languages_line(languages: dict[str, float] | None) -> str:
    if not languages:
        return "unknown"
    top = sorted(languages.items(), key=lambda kv: -kv[1])[:5]
    return ", ".join(f"{name} {pct:.1f}%" for name, pct in top)


def _commit_line(head_commit: dict | None) -> str:
    if not head_commit:
        return "unknown"
    sha = str(head_commit.get("id") or head_commit.get("sha") or "unknown")[:12]
    title = head_commit.get("title") or ""
    date = head_commit.get("committed_date") or head_commit.get("created_at") or ""
    return " ".join(part for part in (sha, title, f"({date})" if date else "") if part)


def render_header(
    repo: Repo,
    head_commit: dict | None,
    languages: dict[str, float] | None,
    *,
    mode: str,
    counts: tuple[int, int, int, int],
    approx_tokens: int,
) -> str:
    included, outlined, listed, skipped = counts
    topics = ", ".join(repo.topics) if repo.topics else "-"
    return (
        f"# Repository: {repo.path_with_namespace}\n"
        f"- URL: {repo.web_url}\n"
        f"- Default branch: {repo.default_branch or 'unknown'}\n"
        f"- HEAD: {_commit_line(head_commit)}\n"
        f"- Description: {repo.description or '-'}\n"
        f"- Topics: {topics}\n"
        f"- Languages (top 5 %): {_languages_line(languages)}\n"
        f"- Digest: mode={mode}, files included={included}, outlined={outlined}, "
        f"listed-only={listed}, skipped={skipped}, ~{approx_tokens} tokens\n"
    )


def render_not_included(
    listed: list[FileEntry], skipped: list[tuple[str, str]], budget_listed: list[str]
) -> str:
    lines = ["## Not included"]
    tests = [e.path for e in listed if e.tier == "test"]
    if tests:
        lines.append(f"- Test files (listed in tree only): {len(tests)}")
        lines.extend(f"  - {p}" for p in tests[:LIST_CAP])
        if len(tests) > LIST_CAP:
            lines.append(f"  - ... and {len(tests) - LIST_CAP} more")
    others = [e.path for e in listed if e.tier != "test"]
    if others:
        lines.append(f"- Listed only (no content or outline): {len(others)}")
        lines.extend(f"  - {p}" for p in others[:LIST_CAP])
        if len(others) > LIST_CAP:
            lines.append(f"  - ... and {len(others) - LIST_CAP} more")
    if budget_listed:
        lines.append(f"- Over budget, listed only: {len(budget_listed)}")
        lines.extend(f"  - {p}" for p in budget_listed[:LIST_CAP])
        if len(budget_listed) > LIST_CAP:
            lines.append(f"  - ... and {len(budget_listed) - LIST_CAP} more")
    if skipped:
        reasons = Counter(reason for _, reason in skipped)
        summary = ", ".join(f"{n} {reason}" for reason, n in sorted(reasons.items()))
        lines.append(f"- Skipped: {summary}")
    if len(lines) == 1:
        lines.append("- None")
    return "\n".join(lines) + "\n"


class Packer:
    def __init__(self, capacity: int) -> None:
        self.capacity = max(capacity, 0)
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.capacity - self.used

    def try_add(self, block: str) -> bool:
        cost = count_tokens(block)
        if cost > self.remaining:
            return False
        self.used += cost
        return True

    def place_full(self, entry: FileEntry, text: str, max_lines: int) -> tuple[str, str] | None:
        """Return (mode, block) when the file fits, fully or partially; None otherwise."""
        body, cut = truncate_lines(text, max_lines)
        mode = "truncated" if cut else "full"
        block = render_block(entry, mode, body)
        if self.try_add(block):
            return mode, block
        if self.remaining >= MIN_PARTIAL_TOKENS:
            part = truncate_to_tokens(body, self.remaining - BLOCK_OVERHEAD_TOKENS)
            block = render_block(entry, "truncated", f"{part}\n... [truncated to fit budget]")
            if self.try_add(block):
                return "truncated", block
        return None
