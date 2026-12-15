# syntax=docker/dockerfile:1
# Build from the repository root: docker build -f backend/Dockerfile .
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    EVOPROBE_DATA_ROOT=/app/data \
    EVOPROBE_AGENT_DB=/app/state/agent.sqlite3

WORKDIR /app

COPY backend/pyproject.toml backend/uv.lock backend/README.md ./
RUN uv sync --frozen --no-install-project

COPY backend/src ./src
COPY backend/scripts ./scripts
COPY data ./data

RUN uv sync --frozen

EXPOSE 8000
CMD ["uv", "run", "--no-dev", "uvicorn", "evoprobe.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
