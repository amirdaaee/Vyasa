import re
from dataclasses import dataclass
from datetime import UTC, datetime

from vyasa.models import Repo


@dataclass(frozen=True)
class Section:
    key: str
    title: str
    description: str


SECTIONS: list[Section] = [
    Section(
        key="overview",
        title="Overview",
        description="Purpose, domain, tech stack, status, owners and links.",
    ),
    Section(
        key="architecture",
        title="Architecture",
        description="Modules, layers, entry points, request and data flow.",
    ),
    Section(
        key="interfaces",
        title="Interfaces",
        description="HTTP, gRPC, GraphQL, events, queues and CLI exposed by the repo.",
    ),
    Section(
        key="data-model",
        title="Data Model",
        description="Entities, schemas, storage and migrations.",
    ),
    Section(
        key="configuration",
        title="Configuration",
        description="Environment variables, config files, feature flags and secret names.",
    ),
    Section(
        key="operations",
        title="Operations",
        description="Build, test, run, deploy, CI/CD and infrastructure.",
    ),
    Section(
        key="dependencies",
        title="Dependencies",
        description=(
            "Internal services and repos it calls or is called by, external SaaS, key libraries."
        ),
    ),
    Section(
        key="conventions",
        title="Conventions",
        description="Code conventions, gotchas, known issues and glossary.",
    ),
]

SECTION_BY_KEY: dict[str, Section] = {s.key: s for s in SECTIONS}
SECTION_BY_TITLE: dict[str, Section] = {s.title.lower(): s for s in SECTIONS}

_H2_RE = re.compile(r"^ {0,3}##(?!#)[ \t]*(?P<title>.*?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^ {0,3}(```|~~~)")
_NO_CHANGES_RE = re.compile(r"[\s`*'\".]*NO_CHANGES[\s`*'\".]*", re.IGNORECASE)
_OUTER_FENCE_RE = re.compile(r"^\s*(```|~~~)[^\n]*\n(?P<body>.*)\n\s*\1\s*$", re.DOTALL)


def _normalize_title(title: str) -> str:
    return " ".join(title.split()).lower()


def _unwrap_outer_fence(markdown: str) -> str:
    match = _OUTER_FENCE_RE.match(markdown)
    return match.group("body") if match else markdown


def is_no_changes(markdown: str) -> bool:
    return _NO_CHANGES_RE.fullmatch(markdown) is not None


def parse_sections(markdown: str) -> dict[str, str]:
    if is_no_changes(markdown):
        return {}

    text = _unwrap_outer_fence(markdown)
    buckets: dict[str, list[str]] = {}
    current: str | None = None
    in_fence = False

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            heading = _H2_RE.match(line)
            section = (
                SECTION_BY_TITLE.get(_normalize_title(heading.group("title"))) if heading else None
            )
            if section is not None:
                current = section.key
                buckets.setdefault(current, [])
                continue
        if current is not None:
            buckets[current].append(line)

    return {s.key: "\n".join(buckets[s.key]).strip() for s in SECTIONS if s.key in buckets}


def render_section(key: str, body: str, repo: Repo, sha: str) -> str:
    title = SECTION_BY_KEY[key].title
    updated = datetime.now(UTC).date().isoformat()
    return (
        f"# {repo.path_with_namespace} — {title}\n\n"
        f"> Source: {repo.web_url} @ {sha[:12]} · Updated: {updated}\n\n"
        f"{body.strip()}\n"
    )


def merge_sections(previous: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    merged = {**previous, **updates}
    ordered = {s.key: merged[s.key] for s in SECTIONS if s.key in merged}
    ordered.update({k: v for k, v in merged.items() if k not in ordered})
    return ordered


def render_previous_for_prompt(sections: dict[str, str]) -> str:
    parts = [
        f"## {SECTION_BY_KEY[s.key].title}\n\n{sections[s.key].strip()}"
        for s in SECTIONS
        if s.key in sections
    ]
    return "\n\n".join(parts)
