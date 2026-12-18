FROM python:3.13-slim AS build

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-editable --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

RUN TIKTOKEN_CACHE_DIR=/opt/tiktoken /app/.venv/bin/python -c \
    "import tiktoken; tiktoken.get_encoding('o200k_base')"


FROM python:3.13-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 vyasa \
    && useradd --system --uid 10001 --gid vyasa --no-create-home --shell /usr/sbin/nologin vyasa \
    && mkdir -p /config /data \
    && chown vyasa:vyasa /data

COPY --from=build /app/.venv /app/.venv
COPY --from=build /opt/tiktoken /opt/tiktoken

ENV PATH="/app/.venv/bin:$PATH" \
    VYASA_CONFIG=/config/config.yaml \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken

WORKDIR /app

VOLUME /data

USER vyasa

HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD ["vyasa", "healthcheck"]

ENTRYPOINT ["vyasa"]
CMD ["run"]
