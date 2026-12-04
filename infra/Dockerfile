# syntax=docker/dockerfile:1
# ragmark API image: Python 3.12 slim + uv, non-root. Build from the repo root:
#   docker build -f infra/Dockerfile -t ragmark .
# Not built in CI yet (unverified).
# Image tags are unverified (2026-12-03); pin digests before publishing.

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra pg --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra pg --no-editable

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 ragmark \
    && mkdir -p /data/docs \
    && chown -R ragmark:ragmark /data
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY configs ./configs
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    RAGMARK_DB=/data/ragmark.db \
    RAGMARK_INGEST_ROOT=/data/docs \
    RAGMARK_EMBEDDER=fake
USER ragmark
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "ragmark.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
