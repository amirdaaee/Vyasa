from pathlib import Path
from typing import Literal

from vyasa.config import DigestSettings
from vyasa.log import get_logger
from vyasa.models import Digest, FileEntry, Repo
from vyasa.processor.digest.outline import outline_source
from vyasa.processor.digest.render import (
    Packer,
    prune_migrations,
    read_text,
    render_block,
    render_header,
    render_not_included,
    sort_key,
)
from vyasa.processor.digest.tokens import count_tokens, truncate_to_tokens
from vyasa.processor.digest.tree import render_tree
from vyasa.processor.digest.types import PathMatcher
from vyasa.processor.digest.walk import walk_repo

RESERVE_CAP_TOKENS = 1500
MIN_OUTLINE_TOKENS = 40
CHANGELOG_LINES = 80
FULL_TIERS = {"doc", "manifest", "deploy", "contract", "entry"}
CHANGELOG_STEMS = {"changelog", "changes", "history"}

log = get_logger(__name__)


def mode_for(all_full: bool, source_full: int) -> Literal["full", "outline", "mixed"]:
    if all_full:
        return "full"
    return "outline" if source_full == 0 else "mixed"


def assemble(
    repo: Repo,
    head_commit: dict | None,
    languages: dict[str, float] | None,
    *,
    mode: str,
    counts: tuple[int, int, int, int],
    body: str,
) -> str:
    approx = 0
    text = ""
    for _ in range(2):
        header = render_header(
            repo, head_commit, languages, mode=mode, counts=counts, approx_tokens=approx
        )
        text = header + "\n" + body
        approx = count_tokens(text)
    return text


def _line_limit(entry: FileEntry, max_lines: int) -> int:
    stem = entry.path.rsplit("/", 1)[-1].lower().split(".", 1)[0]
    if stem in CHANGELOG_STEMS:
        return min(max_lines, CHANGELOG_LINES)
    return max_lines


def _tree_section(tree: str) -> str:
    return f"## Directory structure\n```text\n{tree}\n```\n"


def _files_section(blocks: list[str]) -> str:
    body = "".join(f"{b}\n" for b in blocks) if blocks else "(no file contents included)\n"
    return f"## Files\n{body}"


def _fit_to_budget(text: str, budget: int) -> tuple[str, bool]:
    if count_tokens(text) <= budget:
        return text, False
    return truncate_to_tokens(text, budget), True


def build_full_digest(
    root: Path,
    repo: Repo,
    settings: DigestSettings,
    ignore: PathMatcher,
    *,
    head_commit: dict | None = None,
    languages: dict[str, float] | None = None,
    budget: int | None = None,
) -> Digest:
    budget = settings.input_token_budget if budget is None else budget
    walk = walk_repo(root, ignore, settings.max_file_bytes)
    entries, pruned = prune_migrations(walk.entries)
    skipped = [*walk.skipped, *pruned]
    tree = render_tree(
        [e.path for e in entries], settings.tree_max_depth, settings.tree_max_entries_per_dir
    )

    content_candidates = [e for e in entries if settings.include_tests or e.tier != "test"]
    listed: list[FileEntry] = [e for e in entries if e not in content_candidates]
    texts: dict[str, str] = {}
    for entry in sorted(content_candidates, key=sort_key):
        text = read_text(root, entry.path)
        if text is None:
            skipped.append((entry.path, "unreadable"))
        else:
            texts[entry.path] = text
    ordered = [e for e in sorted(content_candidates, key=sort_key) if e.path in texts]

    full_blocks = [render_block(e, "full", texts[e.path]) for e in ordered]
    full_body = f"{_tree_section(tree)}\n{_files_section(full_blocks)}"
    full_not = render_not_included(listed, skipped, [])
    full_text = assemble(
        repo,
        head_commit,
        languages,
        mode="full",
        counts=(len(ordered), 0, len(listed), len(skipped)),
        body=f"{full_body}\n{full_not}",
    )
    if count_tokens(full_text) <= budget:
        return Digest(
            text=full_text,
            token_count=count_tokens(full_text),
            mode="full",
            files_included=len(ordered),
            files_outlined=0,
            files_skipped=len(listed) + len(skipped),
            truncated=False,
        )

    reserve = min(RESERVE_CAP_TOKENS, budget // 10)
    fixed = count_tokens(
        assemble(
            repo,
            head_commit,
            languages,
            mode="mixed",
            counts=(0, 0, 0, 0),
            body=f"{_tree_section(tree)}\n{_files_section([])}",
        )
    )
    packer = Packer(budget - fixed - reserve)

    blocks: list[str] = []
    source_full = 0
    outlined = 0
    included = 0
    truncated = False
    over_budget: list[str] = []
    not_included: list[FileEntry] = list(listed)

    for entry in ordered:
        text = texts[entry.path]
        if entry.tier in FULL_TIERS:
            placed = packer.place_full(entry, text, _line_limit(entry, settings.max_lines_per_file))
        elif entry.tier == "source":
            if settings.outline_mode != "treesitter" or entry.language is None:
                not_included.append(entry)
                continue
            if packer.remaining < MIN_OUTLINE_TOKENS:
                over_budget.append(entry.path)
                truncated = True
                continue
            outline = outline_source(text, entry.language)
            if outline is None:
                not_included.append(entry)
                continue
            block = render_block(entry, "outline", outline)
            placed = ("outline", block) if packer.try_add(block) else None
        else:
            placed = packer.place_full(entry, text, settings.max_lines_per_file)

        if placed is None:
            over_budget.append(entry.path)
            truncated = True
            continue
        mode, block = placed
        blocks.append(block)
        if mode == "outline":
            outlined += 1
        else:
            included += 1
            if entry.tier == "source":
                source_full += 1
            if mode == "truncated":
                truncated = True

    rest = [e for e in not_included if e.path not in over_budget]
    not_list = render_not_included(rest, skipped, over_budget)
    listed_count = len(rest) + len(over_budget)
    body = f"{_tree_section(tree)}\n{_files_section(blocks)}\n{not_list}"
    mode = mode_for(False, source_full)
    text = assemble(
        repo,
        head_commit,
        languages,
        mode=mode,
        counts=(included, outlined, listed_count, len(skipped)),
        body=body,
    )
    if count_tokens(text) > budget:
        truncated = True
        text = assemble(
            repo,
            head_commit,
            languages,
            mode=mode,
            counts=(included, outlined, listed_count, len(skipped)),
            body=f"{_tree_section(tree)}\n{_files_section(blocks)}",
        )
    text, cut = _fit_to_budget(text, budget)
    truncated = truncated or cut
    log.debug(
        "digest_built",
        repo=repo.path_with_namespace,
        mode=mode,
        included=included,
        outlined=outlined,
        listed=listed_count,
        tokens=count_tokens(text),
        budget=budget,
    )
    return Digest(
        text=text,
        token_count=count_tokens(text),
        mode=mode,
        files_included=included,
        files_outlined=outlined,
        files_skipped=listed_count + len(skipped),
        truncated=truncated,
    )
