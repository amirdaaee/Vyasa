import re

from vyasa.models import Repo
from vyasa.processor.sections import (
    SECTION_BY_KEY,
    SECTION_BY_TITLE,
    SECTIONS,
    merge_sections,
    parse_sections,
    render_previous_for_prompt,
    render_section,
)


def make_repo() -> Repo:
    return Repo(
        project_id=1,
        path_with_namespace="my-org/platform/billing",
        name="billing",
        default_branch="main",
        http_url_to_repo="https://gitlab.example.com/my-org/platform/billing.git",
        web_url="https://gitlab.example.com/my-org/platform/billing",
    )


def test_section_contract() -> None:
    assert [s.key for s in SECTIONS] == [
        "overview",
        "architecture",
        "interfaces",
        "data-model",
        "configuration",
        "operations",
        "dependencies",
        "conventions",
    ]
    assert SECTION_BY_KEY["data-model"].title == "Data Model"
    assert SECTION_BY_TITLE["data model"].key == "data-model"


def test_parse_normal() -> None:
    markdown = """# my-org/platform/billing

## Overview
Billing service.

- owner: payments

## Architecture

Layers: api -> service -> repo.

## Conventions
Use snake_case.
"""
    result = parse_sections(markdown)
    assert list(result) == ["overview", "architecture", "conventions"]
    assert result["overview"] == "Billing service.\n\n- owner: payments"
    assert result["architecture"] == "Layers: api -> service -> repo."
    assert result["conventions"] == "Use snake_case."


def test_parse_tolerates_heading_variants() -> None:
    markdown = "##   overview   \n\nA\n\n## DATA   model ##\n\nB\n\n  ## Operations #\nC\n"
    result = parse_sections(markdown)
    assert result == {"overview": "A", "data-model": "B", "operations": "C"}


def test_parse_unknown_heading_appended_to_previous_section() -> None:
    markdown = "## Overview\nintro\n\n## Random Extra\nmore text\n\n## Interfaces\nHTTP API\n"
    result = parse_sections(markdown)
    assert result["overview"] == "intro\n\n## Random Extra\nmore text"
    assert result["interfaces"] == "HTTP API"


def test_parse_ignores_content_before_first_known_heading() -> None:
    markdown = "# Repo preamble\n\nSome chatter.\n\n## Unknown Start\nhidden\n\n## Overview\nseen\n"
    result = parse_sections(markdown)
    assert result == {"overview": "seen"}


def test_parse_ignores_h2_inside_code_fence() -> None:
    markdown = "## Operations\n```bash\n## not a heading\nmake test\n```\n## Conventions\nx\n"
    result = parse_sections(markdown)
    assert result["operations"] == "```bash\n## not a heading\nmake test\n```"
    assert result["conventions"] == "x"


def test_parse_unwraps_outer_fence() -> None:
    markdown = "```markdown\n## Overview\nwrapped\n\n## Architecture\nalso\n```\n"
    assert parse_sections(markdown) == {"overview": "wrapped", "architecture": "also"}


def test_parse_no_changes() -> None:
    assert parse_sections("NO_CHANGES") == {}
    assert parse_sections("  `NO_CHANGES`\n") == {}
    assert parse_sections("no_changes") == {}


def test_parse_empty() -> None:
    assert parse_sections("") == {}


def test_render_section() -> None:
    repo = make_repo()
    content = render_section("architecture", "  Body here.  ", repo, "0123456789abcdef")

    lines = content.split("\n")
    assert lines[0] == "# my-org/platform/billing — Architecture"
    assert lines[1] == ""
    assert re.fullmatch(
        r"> Source: https://gitlab\.example\.com/my-org/platform/billing "
        r"@ 0123456789ab · Updated: \d{4}-\d{2}-\d{2}",
        lines[2],
    )
    assert lines[3] == ""
    assert content.endswith("Body here.\n")
    assert content.split("\n\n", 2)[2] == "Body here.\n"


def test_merge_sections_overrides_and_orders() -> None:
    previous = {"conventions": "old c", "overview": "old o"}
    updates = {"overview": "new o", "operations": "new ops"}
    merged = merge_sections(previous, updates)
    assert merged == {"overview": "new o", "operations": "new ops", "conventions": "old c"}
    assert list(merged) == ["overview", "operations", "conventions"]


def test_merge_sections_does_not_mutate_inputs() -> None:
    previous = {"overview": "a"}
    merge_sections(previous, {"overview": "b"})
    assert previous == {"overview": "a"}


def test_render_previous_for_prompt_order() -> None:
    text = render_previous_for_prompt({"conventions": "C", "overview": "O"})
    assert text == "## Overview\n\nO\n\n## Conventions\n\nC"


def test_render_previous_for_prompt_empty() -> None:
    assert render_previous_for_prompt({}) == ""


def test_round_trip() -> None:
    sections = {"overview": "O body", "data-model": "D body"}
    markdown = render_previous_for_prompt(sections)
    assert parse_sections(markdown) == sections
