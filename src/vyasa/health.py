import os
from pathlib import Path

HEARTBEAT_NAME = "heartbeat"


def heartbeat_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / HEARTBEAT_NAME


def touch_heartbeat(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    os.utime(path, None)


def heartbeat_age(path: Path, now: float) -> float | None:
    try:
        return max(now - path.stat().st_mtime, 0.0)
    except FileNotFoundError:
        return None
