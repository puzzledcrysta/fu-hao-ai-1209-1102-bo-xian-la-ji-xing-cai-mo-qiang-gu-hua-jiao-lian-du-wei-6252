FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PULTRUSION_DB_PATH=/app/data/mold_journal.sqlite3 \
    PULTRUSION_HOST=0.0.0.0 \
    PULTRUSION_PORT=18481

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

RUN mkdir -p /app/data

EXPOSE 18481

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:18481/healthz', timeout=2).read()"

CMD ["python3", "-m", "pultrusion_cure_grad.cli", "serve", "--host", "0.0.0.0", "--port", "18481"]
