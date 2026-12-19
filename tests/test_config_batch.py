from datetime import timedelta

import pytest

from vyasa.config import BatchSettings, LLMSettings


def test_batch_defaults() -> None:
    cfg = LLMSettings().batch
    assert cfg == BatchSettings()
    assert cfg.min_requests == 5
    assert cfg.poll_interval == timedelta(minutes=5)
    assert cfg.max_wait == timedelta(hours=26)
    assert cfg.fallback == "sync"
    assert cfg.max_batch_bytes == 150 * 1024 * 1024
    assert cfg.provider_only == []


def test_batch_durations_accept_strings() -> None:
    cfg = BatchSettings(poll_interval="10m", max_wait="1d")
    assert cfg.poll_interval == timedelta(minutes=10)
    assert cfg.max_wait == timedelta(days=1)


def test_batch_mode_requires_openrouter_style() -> None:
    with pytest.raises(ValueError, match="requires llm.reasoning_style: openrouter"):
        LLMSettings(mode="batch", reasoning_style="openai")


def test_batch_mode_accepts_openrouter_style() -> None:
    assert LLMSettings(mode="batch").mode == "batch"


def test_max_batch_bytes_cannot_exceed_hard_limit() -> None:
    with pytest.raises(ValueError):
        BatchSettings(max_batch_bytes=200 * 1024 * 1024 + 1)


def test_min_requests_must_be_positive() -> None:
    with pytest.raises(ValueError):
        BatchSettings(min_requests=0)


def test_unknown_batch_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        BatchSettings(bogus=1)  # type: ignore[call-arg]


def test_fallback_value_is_validated() -> None:
    with pytest.raises(ValueError):
        BatchSettings(fallback="retry")  # type: ignore[arg-type]
