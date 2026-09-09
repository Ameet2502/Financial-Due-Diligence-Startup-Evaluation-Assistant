FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# build-essential covers the rare sentence-transformers/torch transitive
# dependency without a prebuilt wheel on slim images; curl is needed for the
# HEALTHCHECK below. PDF parsing (PyMuPDF) and the reranker (sentence-
# transformers) both ship self-contained wheels, so no poppler/tesseract/
# OpenGL system packages are required.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-fetch tiktoken's cl100k_base vocab now, while the build has network
# access, and bake it into the image. Without this, the first chunking call
# at runtime would try to download it from openaipublic.blob.core.windows.net
# - a silent, avoidable external network dependency at odds with this
# project's "local models only" data-privacy goal. See app/ingestion/
# chunking.py for the runtime fallback if this cache is ever unavailable.
ENV TIKTOKEN_CACHE_DIR=/app/.tiktoken_cache
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY app ./app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
