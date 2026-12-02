FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.14 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

FROM python:3.12-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 tollgate

WORKDIR /app

COPY --chown=tollgate:tollgate --from=builder /app/.venv /app/.venv
COPY --chown=tollgate:tollgate --from=builder /app/src /app/src
COPY --chown=tollgate:tollgate configs ./configs

RUN mkdir -p /app/var/outbox /app/data /app/artifacts \
    && chown tollgate:tollgate /app /app/var /app/var/outbox /app/data /app/artifacts

USER tollgate

ENV PATH="/app/.venv/bin:$PATH" \
    OMP_NUM_THREADS="1" \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz', timeout=2)"

CMD ["uvicorn", "tollgate.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
