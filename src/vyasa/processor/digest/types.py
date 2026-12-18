from typing import Protocol


class PathMatcher(Protocol):
    def matches(self, path: str, is_dir: bool = False) -> bool: ...
