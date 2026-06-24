FROM python:3.12-slim AS base

# System deps: psycopg2 needs libpq, lightgbm needs libgomp at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/

# Non-root user — never run the app as root in a container
RUN useradd --create-home --shell /bin/bash forexai \
    && mkdir -p /app/logs /app/data /app/models \
    && chown -R forexai:forexai /app
USER forexai

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "app.dashboard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
