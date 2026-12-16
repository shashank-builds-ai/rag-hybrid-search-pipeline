FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY sample_corpus ./sample_corpus
COPY eval ./eval

# Build the sample index at image-build time so the container answers
# questions immediately, with no API key and no network access.
RUN rag-hybrid ingest sample_corpus --index /app/index.json

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

ENV RAG_INDEX_PATH=/app/index.json
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "rag_hybrid.api:app", "--host", "0.0.0.0", "--port", "8000"]
