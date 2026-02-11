FROM python:3.12-slim

WORKDIR /app

# System dependencies for Pillow and audio processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libjpeg-dev \
    libpng-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir ".[daily]"

COPY src/ src/
COPY scripts/ scripts/

# Ingest knowledge base docs at build time
RUN python -m src.knowledge.ingest || true

EXPOSE 8000

# Default: run the webhook server (which spawns bots on MEETING_STARTED)
CMD ["uvicorn", "src.scheduling.webhooks:app", "--host", "0.0.0.0", "--port", "8000"]
