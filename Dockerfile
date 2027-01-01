FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    PORT=8000

WORKDIR /app

# CPU-only PyTorch. The default wheel bundles about 2 GB of GPU libraries we cannot use.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Download the embedding model while building, so the container needs no internet to start
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
# Optional: also bake in the reranker model (about 90 MB). Build with
#   docker compose build --build-arg PRELOAD_RERANKER=1     (or set it under build.args)
# only if you will run with RERANK=true; the container is offline at run time.
ARG PRELOAD_RERANKER=0
ARG RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN if [ "$PRELOAD_RERANKER" = "1" ]; then python -c "from sentence_transformers import CrossEncoder; CrossEncoder('$RERANK_MODEL')"; fi
ENV HF_HUB_OFFLINE=1

# Only the files the API needs (no tests, no documents, no secrets)
COPY api.py auth.py db.py llm.py logging_setup.py retriever.py hybrid.py embedder.py store.py healthcheck.py ./

# Run as a normal user, not root. The database lives in /app/data, which a volume can mount.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data \
    && chown app:app /app/data
ENV DATABASE_PATH=/app/data/chatbot.db \
    LOG_FILE=
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD ["python", "healthcheck.py"]

# One worker on purpose: the rate limiter counts in memory, and the model needs RAM
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
