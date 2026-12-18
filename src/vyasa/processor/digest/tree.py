import posixpath
from collections import Counter
from dataclasses import dataclass, field

EXT_SUMMARY_LIMIT = 4


@dataclass
class _Node:
    dirs: dict[str, "_Node"] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)

    def file_count(self) -> int:
        return len(self.files) + sum(d.file_count() for d in self.dirs.values())

    def exts(self, counter: Counter[str] | None = None) -> Counter[str]:
        counter = counter if counter is not None else Counter()
        for name in self.files:
            counter[_ext(name)] += 1
        for child in self.dirs.values():
            child.exts(counter)
        return counter


def _ext(name: str) -> str:
    return posixpath.splitext(name)[1] or "(none)"


def _summary(node: _Node) -> str:
    total = node.file_count()
    parts = [f"{n} {ext}" for ext, n in _ranked(node.exts())[:EXT_SUMMARY_LIMIT]]
    return f"{total} files: {', '.join(parts)}" if parts else f"{total} files"


def _ranked(counter: Counter[str]) -> list[tuple[str, int]]:
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))


def _build(paths: list[str]) -> _Node:
    root = _Node()
    for path in paths:
        parts = path.split("/")
        node = root
        for part in parts[:-1]:
            node = node.dirs.setdefault(part, _Node())
        node.files.append(parts[-1])
    return root


def _render(
    node: _Node, prefix: str, depth: int, max_depth: int, max_entries: int, out: list[str]
) -> None:
    items: list[tuple[str, object]] = [
        *((name, child) for name, child in sorted(node.dirs.items())),
        *((name, None) for name in sorted(node.files)),
    ]
    shown = items
    overflow: _Node | None = None
    if len(items) > max_entries:
        shown = items[: max(max_entries - 1, 1)]
        overflow = _Node()
        for name, child in items[len(shown) :]:
            if child is None:
                overflow.files.append(name)
            else:
                overflow.dirs[name] = child

    for index, (name, child) in enumerate(shown):
        last = index == len(shown) - 1 and overflow is None
        branch = "└── " if last else "├── "
        child_prefix = prefix + ("    " if last else "│   ")
        if child is None:
            out.append(f"{prefix}{branch}{name}")
        elif depth + 1 > max_depth:
            out.append(f"{prefix}{branch}{name}/ ({_summary(child)})")
        else:
            out.append(f"{prefix}{branch}{name}/")
            _render(child, child_prefix, depth + 1, max_depth, max_entries, out)

    if overflow is not None:
        out.append(f"{prefix}└── … {overflow.file_count()} more ({_summary(overflow)})")


def render_tree(paths: list[str], max_depth: int, max_entries_per_dir: int) -> str:
    if not paths:
        return "(empty)"
    out: list[str] = []
    _render(_build(sorted(set(paths))), "", 0, max_depth, max(max_entries_per_dir, 2), out)
    return "\n".join(out)
