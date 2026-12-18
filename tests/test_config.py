import os
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from vyasa.config import DEFAULT_IGNORE, GitLabSettings, IgnoreSettings, LLMSettings, Settings
from vyasa.errors import ConfigError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("VYASA_") or name in {
            "GITLAB_TOKEN",
            "LLM_API_KEY",
            "OPENVIKING_API_KEY",
        }:
            monkeypatch.delenv(name, raising=False)


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_yaml(tmp_path: Path) -> None:
    path = write_yaml(
        tmp_path,
        """
gitlab:
  url: https://git.example.com
  groups: [a/b, c]
  repos: [x/y/z]
llm:
  model: openai/gpt-4o
  reasoning_style: openai
schedule:
  interval: 30m
state:
  data_dir: /tmp/vyasa-data
""",
    )
    settings = Settings.load(path)

    assert settings.gitlab.url == "https://git.example.com"
    assert settings.gitlab.groups == ["a/b", "c"]
    assert settings.gitlab.repos == ["x/y/z"]
    assert settings.llm.model == "openai/gpt-4o"
    assert settings.llm.reasoning_style == "openai"
    assert settings.schedule.interval == timedelta(minutes=30)
    assert settings.state.db_path == Path("/tmp/vyasa-data/vyasa.db")
    assert settings.state.work_dir == Path("/tmp/vyasa-data/work")
    assert settings.logging.json_logs is True


def test_explicit_missing_file_is_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VYASA_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(ConfigError):
        Settings.load()


def test_env_var_from_config_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "llm:\n  model: from-yaml\n")
    monkeypatch.setenv("VYASA_CONFIG", str(path))
    settings = Settings.load()
    assert settings.llm.model == "from-yaml"


def test_env_overrides_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "llm:\n  model: from-yaml\n  max_retries: 2\n")
    monkeypatch.setenv("VYASA_LLM__MODEL", "from-env")
    settings = Settings.load(path)
    assert settings.llm.model == "from-env"
    assert settings.llm.max_retries == 2


def test_init_kwargs_beat_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VYASA_LLM__MODEL", "from-env")
    settings = Settings(llm={"model": "from-init"})
    assert settings.llm.model == "from-init"


def test_defaults_without_yaml() -> None:
    settings = Settings()
    assert settings.gitlab.url == "https://gitlab.com"
    assert settings.schedule.interval == timedelta(hours=6)
    assert settings.openviking.ov_processing_mode == "semantic_and_vectors"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("6h", timedelta(hours=6)),
        ("30m", timedelta(minutes=30)),
        ("1d", timedelta(days=1)),
        ("90s", timedelta(seconds=90)),
        (3600, timedelta(hours=1)),
        ("3600", timedelta(hours=1)),
    ],
)
def test_interval_parsing(raw: str | int, expected: timedelta) -> None:
    assert Settings(schedule={"interval": raw}).schedule.interval == expected


def test_interval_from_yaml(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "schedule:\n  interval: 30m\n")
    assert Settings.load(path).schedule.interval == timedelta(minutes=30)


def test_interval_invalid_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(schedule={"interval": True})
    with pytest.raises(ValidationError):
        Settings(schedule={"interval": "soon"})


def test_extra_fields_forbidden(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "llm:\n  modle: typo\n")
    with pytest.raises(ConfigError):
        Settings.load(path)


def test_extra_top_level_field_forbidden(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "nonsense: 1\n")
    with pytest.raises(ConfigError):
        Settings.load(path)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("semantic", "semantic_and_vectors"), ("vector", "vectors_only")],
)
def test_processing_mode_mapping(mode: str, expected: str) -> None:
    settings = Settings(openviking={"processing_mode": mode})
    assert settings.openviking.ov_processing_mode == expected


def test_ignore_all_patterns_appends_extra() -> None:
    ignore = IgnoreSettings(extra_patterns=["*.snap", "generated/"])
    patterns = ignore.all_patterns()
    assert patterns == [*DEFAULT_IGNORE, "*.snap", "generated/"]


def test_ignore_patterns_replace_defaults() -> None:
    ignore = IgnoreSettings(patterns=["custom"], extra_patterns=["more"])
    assert ignore.all_patterns() == ["custom", "more"]


def test_secret_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    gitlab = GitLabSettings()
    llm = LLMSettings()

    with pytest.raises(ConfigError, match="GITLAB_TOKEN"):
        gitlab.token()
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        llm.api_key()

    monkeypatch.setenv("GITLAB_TOKEN", "glpat-test")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    assert gitlab.token() == "glpat-test"
    assert llm.api_key() == "sk-test"


def test_openviking_api_key_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings()
    assert settings.openviking.api_key() is None

    monkeypatch.setenv("OPENVIKING_API_KEY", "ov-key")
    assert settings.openviking.api_key() == "ov-key"

    no_auth = Settings(openviking={"api_key_env": ""})
    assert no_auth.openviking.api_key() is None


def test_logging_json_alias(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "logging:\n  json: false\n  level: DEBUG\n")
    settings = Settings.load(path)
    assert settings.logging.json_logs is False
    assert settings.logging.level == "DEBUG"


def test_example_config_loads() -> None:
    example = Path(__file__).resolve().parent.parent / "config.example.yaml"
    settings = Settings.load(example)
    assert settings.gitlab.groups
    assert "*.snap" in settings.ignore.all_patterns()
    assert settings.schedule.interval == timedelta(hours=6)
