# One image runs both the API and the dashboard (the start command decides which).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Install dependencies first so Docker caches this layer until pyproject.toml changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve,ui,gemini]"

COPY sample ./sample
COPY dashboard ./dashboard
COPY eval ./eval

# Never run as root inside the container.
RUN useradd --create-home --uid 10001 app && mkdir -p /app/data && chown -R app /app/data
USER app

EXPOSE 8000
CMD ["sh", "-c", "uvicorn evalops.api:app_factory --factory --host 0.0.0.0 --port ${PORT}"]
