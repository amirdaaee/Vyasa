from vyasa.processor.digest import tokens
from vyasa.processor.digest.tokens import count_tokens, truncate_to_tokens


def test_count_tokens_uses_encoder_when_available() -> None:
    if tokens._load_encoder() is None:
        return
    assert count_tokens("hello world") == 2
    assert count_tokens("") == 0


def test_truncate_keeps_text_within_limit() -> None:
    text = "lorem ipsum dolor sit amet " * 200
    cut = truncate_to_tokens(text, 50)
    assert count_tokens(cut) <= 50
    assert truncate_to_tokens("short", 100) == "short"
    assert truncate_to_tokens("anything", 0) == ""


def test_fallback_when_encoder_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(tokens, "_load_encoder", lambda: None)
    assert count_tokens("a" * 400) == 100
    assert truncate_to_tokens("b" * 400, 10) == "b" * 40
    assert truncate_to_tokens("c" * 8, 10) == "c" * 8


def test_encoder_load_failure_is_graceful(monkeypatch) -> None:
    import tiktoken

    tokens._load_encoder.cache_clear()

    def boom(name: str):
        raise RuntimeError("offline")

    monkeypatch.setattr(tiktoken, "get_encoding", boom)
    try:
        assert tokens._load_encoder() is None
        assert count_tokens("x" * 40) == 10
    finally:
        tokens._load_encoder.cache_clear()
