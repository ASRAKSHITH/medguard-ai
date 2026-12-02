# Production Hardened Dockerfile for MedGuard AI (Render / GCP Cloud Run / AWS ECS)
FROM python:3.13-slim

WORKDIR /app

# Install CA certificates so live HTTPS calls to api.fda.gov succeed in slim Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8050

# Layer-cached dependency install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure writable logs dir and run as non-root user (container security best practice)
RUN mkdir -p /app/logs \
    && useradd -m medguard \
    && chown -R medguard:medguard /app
USER medguard

EXPOSE 8050

# Dynamic $PORT healthcheck compatible with Render (PORT=10000), Cloud Run (PORT=8080), and local (8050)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; p=os.getenv('PORT','8050'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn dashboard:app --host 0.0.0.0 --port ${PORT:-8050}"]
