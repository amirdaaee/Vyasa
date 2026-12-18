import hashlib
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from vyasa.errors import ConfigError
from vyasa.llm.prompts import render_section_contract
from vyasa.log import get_logger

log = get_logger(__name__)

SKILL_FILE = "SKILL.md"
UPDATE_FILE = "UPDATE.md"
_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(?P<meta>.*?)(?:\r?\n)?---[ \t]*(?:\r?\n|\Z)(?P<body>.*)\Z",
    re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    full_prompt: str
    update_prompt: str
    source: str
    hash: str


def bundled_skill_dir() -> Path:
    return Path(str(files("vyasa.llm").joinpath("default_skill")))


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text
    try:
        meta = yaml.safe_load(match.group("meta")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid skill frontmatter: {exc}") from exc
    if not isinstance(meta, dict):
        raise ConfigError("skill frontmatter must be a YAML mapping")
    return meta, match.group("body")


def _read_body(path: Path) -> tuple[dict[str, Any], str]:
    meta, body = _split_frontmatter(path.read_text(encoding="utf-8"))
    body = body.strip()
    if not body:
        raise ConfigError(f"skill file is empty: {path}")
    return meta, body


def _compute_hash(full_prompt: str, update_prompt: str) -> str:
    digest = hashlib.sha256()
    for part in (full_prompt, update_prompt, render_section_contract()):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _build(
    meta: dict[str, Any], full_prompt: str, update_prompt: str, default_name: str, source: str
) -> Skill:
    return Skill(
        name=str(meta.get("name") or default_name),
        description=str(meta.get("description") or "").strip(),
        full_prompt=full_prompt,
        update_prompt=update_prompt,
        source=source,
        hash=_compute_hash(full_prompt, update_prompt),
    )


def _load_bundled() -> Skill:
    directory = bundled_skill_dir()
    meta, full_prompt = _read_body(directory / SKILL_FILE)
    _, update_prompt = _read_body(directory / UPDATE_FILE)
    return _build(meta, full_prompt, update_prompt, directory.name, "bundled")


def load_skill(path: str | Path | None) -> Skill:
    if path is None or path == "":
        return _load_bundled()

    target = Path(path)
    if not target.exists():
        log.warning("skill_path_missing_using_bundled", path=str(target))
        return _load_bundled()

    if target.is_file():
        meta, full_prompt = _read_body(target)
        update_prompt = _read_body(bundled_skill_dir() / UPDATE_FILE)[1]
        return _build(meta, full_prompt, update_prompt, target.stem, str(target))

    skill_file = target / SKILL_FILE
    if not skill_file.is_file():
        raise ConfigError(f"skill directory has no {SKILL_FILE}: {target}")
    meta, full_prompt = _read_body(skill_file)
    update_file = target / UPDATE_FILE
    if update_file.is_file():
        update_prompt = _read_body(update_file)[1]
    else:
        update_prompt = _read_body(bundled_skill_dir() / UPDATE_FILE)[1]
    return _build(meta, full_prompt, update_prompt, target.name, str(target))
