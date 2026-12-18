import os
from dataclasses import dataclass, field
from pathlib import Path

from vyasa.log import get_logger
from vyasa.models import FileEntry
from vyasa.processor.digest.classify import classify, detect_language, is_generated_name
from vyasa.processor.digest.types import PathMatcher

BINARY_PROBE_BYTES = 8192
MAX_LINE_AVG = 300
GENERATED_MARKERS = ("code generated", "do not edit", "@generated")

log = get_logger(__name__)


@dataclass(slots=True)
class WalkResult:
    entries: list[FileEntry] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def _content_skip_reason(data: bytes, path: str) -> str | None:
    if b"\x00" in data[:BINARY_PROBE_BYTES]:
        return "binary"
    text = data.decode("utf-8", errors="replace")
    if text.count("\ufffd") * 100 > len(text):
        return "binary"
    if is_generated_name(path) or any(m in text[:1024].lower() for m in GENERATED_MARKERS):
        return "generated"
    lines = text.count("\n") + 1
    if len(text) / lines > MAX_LINE_AVG:
        return "minified"
    return None


def walk_repo(root: Path, ignore: PathMatcher, max_file_bytes: int) -> WalkResult:
    result = WalkResult()
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        base = Path(dirpath)
        kept_dirs = []
        for name in sorted(dirnames):
            rel = (base / name).relative_to(root).as_posix()
            if (base / name).is_symlink():
                result.skipped.append((rel, "symlink"))
            elif name == ".git" or ignore.matches(rel, is_dir=True):
                log.debug("walk_ignored_dir", path=rel)
            else:
                kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            full = base / name
            rel = full.relative_to(root).as_posix()
            if ignore.matches(rel, is_dir=False):
                continue
            if full.is_symlink():
                result.skipped.append((rel, "symlink"))
                continue
            size = full.stat().st_size
            if size > max_file_bytes:
                result.skipped.append((rel, "too large"))
                continue
            try:
                data = full.read_bytes()
            except OSError as exc:
                result.skipped.append((rel, "unreadable"))
                log.debug("walk_unreadable", path=rel, error=str(exc))
                continue
            reason = _content_skip_reason(data, rel)
            if reason is not None:
                result.skipped.append((rel, reason))
                continue
            result.entries.append(
                FileEntry(
                    path=rel,
                    size=size,
                    tier=classify(rel),
                    language=detect_language(rel),
                )
            )

    result.entries.sort(key=lambda e: e.path)
    result.skipped.sort()
    return result
