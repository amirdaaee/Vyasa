import re
from pathlib import Path

from vyasa.config import DigestSettings
from vyasa.log import get_logger
from vyasa.models import ChangeSet, Digest, Repo
from vyasa.processor.digest.builder import FULL_TIERS, _line_limit, assemble, mode_for
from vyasa.processor.digest.classify import classify
from vyasa.processor.digest.outline import outline_source
from vyasa.processor.digest.render import (
    LIST_CAP,
    MIN_PARTIAL_TOKENS,
    Packer,
    prune_migrations,
    read_text,
    render_block,
    sort_key,
    tier_rank,
)
from vyasa.processor.digest.tokens import count_tokens, truncate_to_tokens
from vyasa.processor.digest.tree import render_tree
from vyasa.processor.digest.types import PathMatcher
from vyasa.processor.digest.walk import walk_repo

RESERVE_CAP_TOKENS = 1500
DIFF_SHARE = 0.4
TREE_DEPTH = 3
DIFF_HEADER_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.MULTILINE)
DIFF_START_RE = re.compile(r"^diff --git ", re.MULTILINE)

log = get_logger(__name__)


def _capped(items: list[str]) -> str:
    if not items:
        return "none"
    shown = ", ".join(items[:LIST_CAP])
    if len(items) > LIST_CAP:
        shown += f" ... (+{len(items) - LIST_CAP} more)"
    return shown


def _changes_section(
    changes: ChangeSet, added: list[str], modified: list[str], deleted: list[str]
) -> str:
    renamed = [f"{old} -> {new}" for old, new in changes.renamed]
    return (
        f"## Changes {changes.from_sha[:12]}..{changes.to_sha[:12]}\n"
        f"- Added ({len(added)}): {_capped(added)}\n"
        f"- Modified ({len(modified)}): {_capped(modified)}\n"
        f"- Deleted ({len(deleted)}): {_capped(deleted)}\n"
        f"- Renamed ({len(renamed)}): {_capped(renamed)}\n"
    )


def _split_diff(diff_text: str) -> list[tuple[str, str]]:
    starts = [m.start() for m in DIFF_START_RE.finditer(diff_text)]
    if not starts:
        return [("", diff_text)] if diff_text.strip() else []
    chunks: list[tuple[str, str]] = []
    if starts[0] > 0:
        chunks.append(("", diff_text[: starts[0]]))
    bounds = [*starts, len(diff_text)]
    for begin, end in zip(bounds, bounds[1:], strict=False):
        chunk = diff_text[begin:end]
        match = DIFF_HEADER_RE.match(chunk)
        chunks.append((match.group(2) if match else "", chunk))
    return chunks


def _diff_section(diff_text: str, cap: int) -> tuple[str, bool]:
    if not diff_text.strip():
        return "## Diff\n(no diff available)\n", False
    ranked = sorted(
        enumerate(_split_diff(diff_text)),
        key=lambda item: (tier_rank(classify(item[1][0])) if item[1][0] else 99, item[0]),
    )
    parts: list[str] = []
    used = 0
    omitted = 0
    for _, (_, chunk) in ranked:
        cost = count_tokens(chunk)
        if used + cost <= cap:
            parts.append(chunk)
            used += cost
        elif cap - used >= MIN_PARTIAL_TOKENS:
            parts.append(f"{truncate_to_tokens(chunk, cap - used)}\n... [diff truncated]")
            used = cap
            omitted += 1
        else:
            omitted += 1
    note = f"\n(diff truncated: {omitted} file diff(s) omitted for budget)" if omitted else ""
    truncated = omitted > 0
    return f"## Diff\n```diff\n{''.join(parts).rstrip()}\n```{note}\n", truncated


def build_incremental_digest(
    root: Path,
    repo: Repo,
    changes: ChangeSet,
    settings: DigestSettings,
    ignore: PathMatcher,
    *,
    budget: int,
    head_commit: dict | None = None,
    languages: dict[str, float] | None = None,
) -> Digest:
    walk = walk_repo(root, ignore, settings.max_file_bytes)
    entries, _ = prune_migrations(walk.entries)
    by_path = {e.path: e for e in entries}

    added = sorted(changes.added)
    deleted = sorted(changes.deleted)
    excluded = {*added, *deleted, *(new for _, new in changes.renamed)}
    modified = sorted(p for p in changes.changed_files if p not in excluded)
    tree = render_tree(
        [e.path for e in entries],
        min(TREE_DEPTH, settings.tree_max_depth),
        settings.tree_max_entries_per_dir,
    )
    changes_text = _changes_section(changes, added, modified, deleted)
    tree_text = f"## Directory structure\n```text\n{tree}\n```\n"
    files_heading = "## Changed files (current content)\n"

    candidates = sorted((by_path[p] for p in changes.changed_files if p in by_path), key=sort_key)
    reserve = min(RESERVE_CAP_TOKENS, budget // 10)
    fixed = count_tokens(
        assemble(
            repo,
            head_commit,
            languages,
            mode="mixed",
            counts=(0, 0, 0, 0),
            body=f"{changes_text}\n{tree_text}\n{files_heading}",
        )
    )
    avail = max(budget - fixed - reserve, 0)
    diff_section, truncated = _diff_section(changes.diff_text, int(avail * DIFF_SHARE))
    packer = Packer(avail - count_tokens(diff_section))

    blocks: list[str] = []
    unplaced: list[str] = []
    over_budget = False
    included = 0
    outlined = 0
    source_full = 0
    for entry in candidates:
        text = read_text(root, entry.path)
        if text is None:
            unplaced.append(entry.path)
            continue
        placed = None
        if entry.tier in FULL_TIERS:
            placed = packer.place_full(entry, text, _line_limit(entry, settings.max_lines_per_file))
        elif entry.tier == "source" and entry.language and settings.outline_mode == "treesitter":
            outline = outline_source(text, entry.language)
            if outline:
                block = render_block(entry, "outline", outline)
                placed = ("outline", block) if packer.try_add(block) else None
        if placed is None:
            unplaced.append(entry.path)
            over_budget = over_budget or entry.tier in FULL_TIERS or entry.tier == "source"
            continue
        mode, block = placed
        blocks.append(block)
        if mode == "outline":
            outlined += 1
        else:
            included += 1
            truncated = truncated or mode == "truncated"
            if entry.tier == "source":
                source_full += 1

    truncated = truncated or over_budget
    all_full = not unplaced and outlined == 0
    mode = mode_for(all_full, source_full)
    files_section = files_heading + "".join(f"{b}\n" for b in blocks)
    if not blocks:
        files_section += "(no changed files with content)\n"
    if unplaced:
        files_section += f"\nNot included (listed only or over budget): {_capped(unplaced)}\n"

    body = f"{changes_text}\n{tree_text}\n{diff_section}\n{files_section}"
    text = assemble(
        repo,
        head_commit,
        languages,
        mode=mode,
        counts=(included, outlined, len(unplaced), 0),
        body=body,
    )
    if count_tokens(text) > budget:
        truncated = True
        text = truncate_to_tokens(text, budget)
    log.debug(
        "incremental_digest_built",
        repo=repo.path_with_namespace,
        changed=len(changes.changed_files),
        included=included,
        outlined=outlined,
        tokens=count_tokens(text),
        budget=budget,
    )
    return Digest(
        text=text,
        token_count=count_tokens(text),
        mode=mode,
        files_included=included,
        files_outlined=outlined,
        files_skipped=len(unplaced),
        truncated=truncated,
    )
