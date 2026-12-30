FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIDEOKB_DATA_DIR=/app/data

COPY pyproject.toml README.md LICENSE ./
COPY videokb ./videokb

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && uv pip install --system --no-cache ".[mcp]" \
    && mkdir -p /app/data /app/inbox

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8765/api/health', timeout=3)"]

CMD ["videokb", "serve", "--host", "0.0.0.0", "--port", "8765", "--no-browser"]
