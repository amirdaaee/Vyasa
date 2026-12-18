from vyasa.llm.prompts import build_full_messages, build_update_messages, render_section_contract
from vyasa.llm.skill import Skill
from vyasa.models import Digest, Repo
from vyasa.processor.sections import SECTIONS


def make_repo(path: str = "my-org/platform/billing") -> Repo:
    return Repo(
        project_id=1,
        path_with_namespace=path,
        name="billing",
        default_branch="main",
        http_url_to_repo="https://gitlab.example.com/x.git",
        web_url="https://gitlab.example.com/x",
    )


def make_digest(text: str = "DIGEST-BODY") -> Digest:
    return Digest(
        text=text,
        token_count=10,
        mode="full",
        files_included=1,
        files_outlined=0,
        files_skipped=0,
        truncated=False,
    )


def make_skill(full: str, update: str = "UPDATE {{sections}}") -> Skill:
    return Skill(
        name="s",
        description="d",
        full_prompt=full,
        update_prompt=update,
        source="test",
        hash="h",
    )


def test_contract_lists_titles_and_descriptions_in_order() -> None:
    lines = render_section_contract().splitlines()

    assert len(lines) == len(SECTIONS)
    assert lines[0] == f"## {SECTIONS[0].title} — {SECTIONS[0].description}"
    assert lines[-1].startswith("## Conventions — ")


def test_full_system_replaces_placeholder() -> None:
    skill = make_skill("Intro\n{{sections}}\nOutro")

    system, _ = build_full_messages(skill, make_repo(), make_digest())

    assert "{{sections}}" not in system
    assert render_section_contract() in system
    assert system.startswith("Intro\n## Overview")
    assert system.endswith("Outro")


def test_contract_appended_when_placeholder_absent() -> None:
    skill = make_skill("Just instructions.\n")

    system, _ = build_full_messages(skill, make_repo(), make_digest())

    assert system.startswith("Just instructions.")
    assert "## Output sections" in system
    assert render_section_contract() in system


def test_system_prompt_is_independent_of_repo_and_digest() -> None:
    skill = make_skill("Static {{sections}}")

    system_a, _ = build_full_messages(skill, make_repo("a/one"), make_digest("X"))
    system_b, _ = build_full_messages(
        skill, make_repo("b/two"), make_digest("Y"), previous={"overview": "old"}
    )

    assert system_a == system_b
    assert "a/one" not in system_a
    assert "DIGEST" not in system_a


def test_full_user_contains_repo_and_digest() -> None:
    skill = make_skill("x")

    _, user = build_full_messages(skill, make_repo(), make_digest("TREE+FILES"))

    assert "my-org/platform/billing" in user
    assert "<repository_digest>\nTREE+FILES\n</repository_digest>" in user
    assert "previous_summary" not in user


def test_previous_summary_included_only_when_given() -> None:
    skill = make_skill("x")
    previous = {"overview": "Old overview text.", "conventions": "Old conventions."}

    _, user = build_full_messages(skill, make_repo(), make_digest(), previous=previous)

    assert '<previous_summary hint="verify against the code; may be outdated">' in user
    assert "## Overview\n\nOld overview text." in user
    assert "## Conventions\n\nOld conventions." in user
    assert user.index("<previous_summary") < user.index("<repository_digest>")


def test_empty_previous_is_treated_as_absent() -> None:
    _, user = build_full_messages(make_skill("x"), make_repo(), make_digest(), previous={})

    assert "previous_summary" not in user


def test_update_system_uses_update_prompt_with_contract() -> None:
    skill = make_skill("FULL", update="UPDATE-ONLY {{sections}}")

    system, _ = build_update_messages(skill, make_repo(), {"overview": "o"}, make_digest())

    assert system.startswith("UPDATE-ONLY ## Overview")
    assert "FULL" not in system
    assert "{{sections}}" not in system


def test_update_user_contains_previous_change_digest_and_rule() -> None:
    skill = make_skill("x")
    previous = {"architecture": "Old arch."}

    _, user = build_update_messages(skill, make_repo(), previous, make_digest("CHANGES"))

    assert "<previous_summary>\n## Architecture\n\nOld arch.\n</previous_summary>" in user
    assert "<change_digest>\nCHANGES\n</change_digest>" in user
    assert "NO_CHANGES" in user
