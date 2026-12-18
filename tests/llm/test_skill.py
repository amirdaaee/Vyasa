from pathlib import Path

import pytest

from vyasa.errors import ConfigError
from vyasa.llm.skill import bundled_skill_dir, load_skill


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_bundled_skill_loads() -> None:
    skill = load_skill(None)

    assert skill.source == "bundled"
    assert skill.name == "vyasa-repo-summary"
    assert skill.description
    assert "{{sections}}" in skill.full_prompt
    assert "NO_CHANGES" in skill.update_prompt
    assert not skill.full_prompt.startswith("---")
    assert len(skill.hash) == 64


def test_bundled_dir_contains_both_files() -> None:
    directory = bundled_skill_dir()

    assert (directory / "SKILL.md").is_file()
    assert (directory / "UPDATE.md").is_file()


def test_missing_path_falls_back_to_bundled(tmp_path: Path) -> None:
    skill = load_skill(tmp_path / "does-not-exist")

    assert skill.source == "bundled"


def test_custom_dir_without_update_uses_bundled_update(tmp_path: Path) -> None:
    _write(tmp_path / "custom" / "SKILL.md", "# Custom full prompt\n\nWrite things.\n")

    skill = load_skill(tmp_path / "custom")

    assert skill.source == str(tmp_path / "custom")
    assert skill.full_prompt == "# Custom full prompt\n\nWrite things."
    assert skill.update_prompt == load_skill(None).update_prompt


def test_custom_dir_with_update_uses_its_own_update(tmp_path: Path) -> None:
    _write(tmp_path / "custom" / "SKILL.md", "full")
    _write(tmp_path / "custom" / "UPDATE.md", "update only\n")

    skill = load_skill(tmp_path / "custom")

    assert skill.update_prompt == "update only"


def test_dir_without_skill_md_is_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(ConfigError, match="SKILL.md"):
        load_skill(tmp_path / "empty")


def test_single_file_is_used_as_skill_md(tmp_path: Path) -> None:
    file_path = _write(tmp_path / "my-skill.md", "Single file prompt.\n")

    skill = load_skill(file_path)

    assert skill.name == "my-skill"
    assert skill.full_prompt == "Single file prompt."
    assert skill.update_prompt == load_skill(None).update_prompt
    assert skill.source == str(file_path)


def test_frontmatter_name_and_description_are_parsed(tmp_path: Path) -> None:
    _write(
        tmp_path / "dir-name" / "SKILL.md",
        "---\nname: custom-name\ndescription: Does a thing.\n---\n\nBody here.\n",
    )

    skill = load_skill(tmp_path / "dir-name")

    assert skill.name == "custom-name"
    assert skill.description == "Does a thing."
    assert skill.full_prompt == "Body here."


def test_name_defaults_to_dir_name_without_frontmatter(tmp_path: Path) -> None:
    _write(tmp_path / "plain" / "SKILL.md", "Body only.")

    skill = load_skill(tmp_path / "plain")

    assert skill.name == "plain"
    assert skill.description == ""


def test_invalid_frontmatter_is_error(tmp_path: Path) -> None:
    _write(tmp_path / "bad" / "SKILL.md", "---\nname: [unclosed\n---\nBody\n")

    with pytest.raises(ConfigError):
        load_skill(tmp_path / "bad")


def test_empty_skill_file_is_error(tmp_path: Path) -> None:
    _write(tmp_path / "blank" / "SKILL.md", "---\nname: x\n---\n\n")

    with pytest.raises(ConfigError, match="empty"):
        load_skill(tmp_path / "blank")


def test_hash_is_stable_across_loads(tmp_path: Path) -> None:
    _write(tmp_path / "s" / "SKILL.md", "full v1")

    assert load_skill(tmp_path / "s").hash == load_skill(tmp_path / "s").hash


def test_hash_changes_when_full_prompt_changes(tmp_path: Path) -> None:
    _write(tmp_path / "s" / "SKILL.md", "full v1")
    before = load_skill(tmp_path / "s").hash

    _write(tmp_path / "s" / "SKILL.md", "full v2")

    assert load_skill(tmp_path / "s").hash != before


def test_hash_changes_when_update_prompt_changes(tmp_path: Path) -> None:
    _write(tmp_path / "s" / "SKILL.md", "full")
    _write(tmp_path / "s" / "UPDATE.md", "update v1")
    before = load_skill(tmp_path / "s").hash

    _write(tmp_path / "s" / "UPDATE.md", "update v2")

    assert load_skill(tmp_path / "s").hash != before


def test_hash_ignores_frontmatter_only_changes(tmp_path: Path) -> None:
    _write(tmp_path / "s" / "SKILL.md", "---\nname: a\n---\nbody")
    before = load_skill(tmp_path / "s").hash

    _write(tmp_path / "s" / "SKILL.md", "---\nname: b\n---\nbody")

    assert load_skill(tmp_path / "s").hash == before
