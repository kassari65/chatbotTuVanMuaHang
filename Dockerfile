FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOST=0.0.0.0

WORKDIR /app

# Install runtime dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy source code, static storefront, and prebuilt SQLite + vector index
COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY static /app/static
COPY data/shopmind.db /app/data/shopmind.db
COPY data/product_embeddings.npz /app/data/product_embeddings.npz

RUN pip install --no-cache-dir --no-deps -e /app

# Pre-download the multilingual ONNX embedding model into /app/data/model_cache at build time
# so cold starts are instant and offline-resilient.
RUN python -c "from shopmind.embeddings import EmbeddingEngine; EmbeddingEngine('fastembed').embed_query('tai nghe')"

ENV HF_HUB_OFFLINE=1

# Non-root user compatible with Hugging Face Spaces (uid 1000)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn shopmind.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
