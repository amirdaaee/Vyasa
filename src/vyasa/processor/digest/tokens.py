from functools import lru_cache
from typing import Any

from vyasa.log import get_logger

ENCODING_NAME = "o200k_base"
CHARS_PER_TOKEN = 4

log = get_logger(__name__)


@lru_cache(maxsize=1)
def _load_encoder() -> Any | None:
    try:
        import tiktoken

        return tiktoken.get_encoding(ENCODING_NAME)
    except Exception as exc:
        log.warning("tiktoken_unavailable", encoding=ENCODING_NAME, error=str(exc))
        return None


def count_tokens(text: str) -> int:
    encoder = _load_encoder()
    if encoder is None:
        return len(text) // CHARS_PER_TOKEN
    return len(encoder.encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    encoder = _load_encoder()
    if encoder is None:
        return text[: max_tokens * CHARS_PER_TOKEN]
    tokens = encoder.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    return encoder.decode(tokens[:max_tokens])
