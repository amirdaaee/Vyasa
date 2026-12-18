from pathspec import PathSpec

_GIT_DIR = ".git"


def _clean(patterns: list[str]) -> list[str]:
    cleaned = []
    for raw in patterns:
        pattern = raw.strip()
        if pattern and not pattern.startswith("#"):
            cleaned.append(pattern)
    return cleaned


class IgnoreMatcher:
    def __init__(self, patterns: list[str]) -> None:
        self._patterns = _clean(patterns)
        self._spec = PathSpec.from_lines("gitignore", self._patterns)

    def matches(self, path: str, is_dir: bool = False) -> bool:
        parts = [part for part in path.split("/") if part]
        for end in range(1, len(parts) + 1):
            candidate = "/".join(parts[:end])
            if end < len(parts) or is_dir:
                candidate += "/"
            if self._spec.match_file(candidate):
                return True
        return False

    def sparse_checkout_lines(self) -> list[str]:
        lines = ["/*"]
        for pattern in self._patterns:
            if pattern.startswith("!"):
                name = pattern[1:]
                if name.rstrip("/") != _GIT_DIR:
                    lines.append(name)
            elif pattern.rstrip("/") != _GIT_DIR:
                lines.append(f"!{pattern}")
        return lines
