from __future__ import annotations

from typing import TYPE_CHECKING

from vyasa.models import Digest, Repo
from vyasa.processor.sections import SECTIONS, render_previous_for_prompt

if TYPE_CHECKING:
    from vyasa.llm.skill import Skill

SECTIONS_PLACEHOLDER = "{{sections}}"


def render_section_contract() -> str:
    return "\n".join(f"## {s.title} — {s.description}" for s in SECTIONS)


def _system_prompt(template: str) -> str:
    contract = render_section_contract()
    if SECTIONS_PLACEHOLDER in template:
        return template.replace(SECTIONS_PLACEHOLDER, contract)
    return f"{template.rstrip()}\n\n## Output sections\n\n{contract}\n"


def full_system_prompt(skill: Skill) -> str:
    return _system_prompt(skill.full_prompt)


def update_system_prompt(skill: Skill) -> str:
    return _system_prompt(skill.update_prompt)


def _repo_header(repo: Repo) -> str:
    branch = repo.default_branch or "unknown"
    return f"Repository: {repo.path_with_namespace} (default branch: {branch})"


def build_full_messages(
    skill: Skill,
    repo: Repo,
    digest: Digest,
    previous: dict[str, str] | None = None,
) -> tuple[str, str]:
    system = _system_prompt(skill.full_prompt)

    parts = [
        f"{_repo_header(repo)}\n\n"
        "Write the knowledge base entry for this repository from the digest below, "
        "following your instructions.",
    ]
    if previous:
        parts.append(
            '<previous_summary hint="verify against the code; may be outdated">\n'
            f"{render_previous_for_prompt(previous)}\n"
            "</previous_summary>"
        )
    parts.append(f"<repository_digest>\n{digest.text}\n</repository_digest>")
    parts.append(
        "Output only the markdown sections, in the contract order, each with its exact "
        "`## Title` heading. No H1, no preamble."
    )
    return system, "\n\n".join(parts)


def build_update_messages(
    skill: Skill,
    repo: Repo,
    previous: dict[str, str],
    digest: Digest,
) -> tuple[str, str]:
    system = _system_prompt(skill.update_prompt)

    parts = [
        f"{_repo_header(repo)}\n\n"
        "Update the existing knowledge base entry below for the changes in the change digest, "
        "following your instructions.",
        f"<previous_summary>\n{render_previous_for_prompt(previous)}\n</previous_summary>",
        f"<change_digest>\n{digest.text}\n</change_digest>",
        "Output only the sections that must change, each as a complete `## Title` section. "
        "If nothing documented changes, output exactly NO_CHANGES.",
    ]
    return system, "\n\n".join(parts)
